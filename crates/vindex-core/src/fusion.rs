//! Cross-channel score fusion and range construction.
//!
//! The pipeline (see DESIGN.md §4): per-query, per-channel raw similarity scores
//! land on a common window grid, get z-score normalized (so weights are
//! meaningful), are combined by a weighted sum, and the top windows are merged
//! into contiguous `[start, end]` ranges.

use std::cmp::Ordering;

use crate::types::TimeSpan;

/// Per-channel fusion weights.
#[derive(Debug, Clone, Copy)]
pub struct Weights {
    pub video: f64,
    pub audio: f64,
    pub speech: f64,
}

impl Default for Weights {
    fn default() -> Self {
        // Down-weighted audio/speech, not equal weights. The Charades/QVHighlights
        // evals showed video is the workhorse and equal-weight fusion (1,1,1)
        // *underperforms* video alone — audio/speech z-score noise drowns the
        // signal. A light audio/speech vote (paired with the activation gate)
        // helps recall without hurting precision. See DESIGN §10.
        Self {
            video: 1.0,
            audio: 0.3,
            speech: 0.3,
        }
    }
}

/// Raw per-window similarity scores for each channel, on the common window grid.
/// `None` means the channel is absent/dropped (e.g. a near-silent video has no
/// usable speech channel) and contributes nothing to fusion.
#[derive(Debug, Default)]
pub struct ChannelRaw {
    pub video: Option<Vec<f64>>,
    pub audio: Option<Vec<f64>>,
    pub speech: Option<Vec<f64>>,
}

/// Fused per-window scores plus the per-channel z-scores (kept for attribution).
#[derive(Debug)]
pub struct Fused {
    pub fused: Vec<f64>,
    pub z_video: Option<Vec<f64>>,
    pub z_audio: Option<Vec<f64>>,
    pub z_speech: Option<Vec<f64>>,
    /// Effective weights actually used per channel after the activation gate
    /// (`base × confidence multiplier`); 0 for absent or gated-out channels.
    pub applied: Weights,
}

/// Per-channel activation gate: attenuates a channel whose evidence for *this
/// query* is weak, so an irrelevant channel can't z-score its way into noise.
///
/// Motivation (DESIGN §10): z-scoring forces every channel to mean 0 / std 1, so
/// even a channel with no relevant content always has *some* window at +2σ. Fused
/// at full weight, that noise competes with real signal from other channels —
/// which is exactly why equal-weight `all` fusion underperformed the best single
/// channel in the Charades/QVHighlights evals.
///
/// The gate scales each channel's weight by its [`channel_confidence`] (the mean
/// of its top z-scores — a *sustained* hotspot, not a lone spike): the multiplier
/// ramps linearly from 0 at `floor` to 1 at `floor + ramp`. A flat noise channel
/// sits near the statistical max of N≈normal samples (~2–3σ for typical window
/// counts) and is suppressed; a channel with a true moment clears the floor.
#[derive(Debug, Clone, Copy)]
pub struct ActivationGate {
    /// Confidence below which a channel is fully gated out.
    pub floor: f64,
    /// Confidence span over which the multiplier ramps 0→1 (0 = hard step).
    pub ramp: f64,
}

impl ActivationGate {
    /// A no-op gate: every present channel passes at its full base weight.
    pub fn disabled() -> Self {
        Self {
            floor: f64::NEG_INFINITY,
            ramp: 0.0,
        }
    }

    /// Weight multiplier in `[0, 1]` for a channel with the given confidence.
    pub fn multiplier(&self, confidence: f64) -> f64 {
        if self.floor.is_infinite() {
            return 1.0;
        }
        if self.ramp <= 0.0 {
            return if confidence >= self.floor { 1.0 } else { 0.0 };
        }
        ((confidence - self.floor) / self.ramp).clamp(0.0, 1.0)
    }
}

impl Default for ActivationGate {
    fn default() -> Self {
        Self::disabled()
    }
}

/// A channel's per-query confidence: the mean of its top few z-scores. Using a
/// small top-set rather than the single max rewards a *sustained* hotspot (a real
/// moment usually spans several adjacent windows) over a lone outlier spike.
pub fn channel_confidence(z: &[f64]) -> f64 {
    const TOP: usize = 3;
    if z.is_empty() {
        return 0.0;
    }
    let mut v: Vec<f64> = z.to_vec();
    v.sort_by(|a, b| cmp_desc(*a, *b));
    let t = v.len().min(TOP);
    v[..t].iter().sum::<f64>() / t as f64
}

/// A contiguous merged range with its peak window and ranking score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MergedRange {
    pub span: TimeSpan,
    pub peak_window: usize,
    pub score: f64,
}

/// Z-score normalize a channel's scores. Returns all-zeros when there is too
/// little signal to normalize (fewer than 2 samples or ~zero variance), so a
/// degenerate channel contributes nothing rather than blowing up.
pub fn zscore(scores: &[f64]) -> Vec<f64> {
    let n = scores.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let mean = scores.iter().sum::<f64>() / n as f64;
    let var = scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / n as f64;
    let std = var.sqrt();
    if std < 1e-8 {
        return vec![0.0; n];
    }
    scores.iter().map(|s| (s - mean) / std).collect()
}

/// Normalize each present channel, apply the activation `gate` to derive each
/// channel's effective weight for this query, and combine into a weighted-sum
/// fused score per window. Pass [`ActivationGate::disabled`] for plain weighted
/// fusion.
pub fn fuse(n_windows: usize, raw: &ChannelRaw, w: Weights, gate: ActivationGate) -> Fused {
    let z_video = raw.video.as_ref().map(|s| zscore(s));
    let z_audio = raw.audio.as_ref().map(|s| zscore(s));
    let z_speech = raw.speech.as_ref().map(|s| zscore(s));

    // Effective weight = base weight × per-query confidence multiplier. An absent
    // channel contributes nothing.
    let eff = |base: f64, z: &Option<Vec<f64>>| match z {
        Some(zz) => base * gate.multiplier(channel_confidence(zz)),
        None => 0.0,
    };
    let applied = Weights {
        video: eff(w.video, &z_video),
        audio: eff(w.audio, &z_audio),
        speech: eff(w.speech, &z_speech),
    };

    let mut fused = vec![0.0; n_windows];
    for (i, f) in fused.iter_mut().enumerate() {
        if let Some(z) = &z_video {
            *f += applied.video * z[i];
        }
        if let Some(z) = &z_audio {
            *f += applied.audio * z[i];
        }
        if let Some(z) = &z_speech {
            *f += applied.speech * z[i];
        }
    }

    Fused {
        fused,
        z_video,
        z_audio,
        z_speech,
        applied,
    }
}

/// Select promising fused windows and merge those that overlap or sit within
/// `gap` seconds into contiguous ranges, ranked by their peak window's score.
///
/// Only windows scoring above `min_score` are seeded. This matters because the
/// window grid overlaps (stride < window length), so *consecutive* windows
/// always touch — without a score floor, low-scoring middle windows would
/// bridge two genuinely separate hotspots into one giant range. The floor keeps
/// the seed pool sparse so the `gap` check can actually separate clusters.
///
/// Over-provisions the pool relative to `k` so several nearby windows can
/// coalesce into one range before we truncate to the top `k`.
pub fn merge_seeds(
    windows: &[TimeSpan],
    fused: &[f64],
    k: usize,
    gap: f64,
    min_score: f64,
) -> Vec<MergedRange> {
    debug_assert_eq!(windows.len(), fused.len());
    if windows.is_empty() || k == 0 {
        return Vec::new();
    }

    // Seed pool: above-floor windows, highest first, over-provisioned for merging.
    let mut by_score: Vec<usize> = (0..fused.len()).filter(|&i| fused[i] > min_score).collect();
    by_score.sort_by(|&a, &b| cmp_desc(fused[a], fused[b]));
    let mut pool: Vec<usize> = by_score.into_iter().take(k * 8).collect();

    // Walk the pool in time order, coalescing adjacent/overlapping windows.
    pool.sort_by(|&a, &b| windows[a].start.partial_cmp(&windows[b].start).unwrap_or(Ordering::Equal));

    let mut ranges: Vec<MergedRange> = Vec::new();
    let mut current: Option<MergedRange> = None;
    for &i in &pool {
        let w = windows[i];
        match current.as_mut() {
            None => {
                current = Some(MergedRange {
                    span: w,
                    peak_window: i,
                    score: fused[i],
                });
            }
            Some(cur) => {
                let adjacent = w.overlaps(&cur.span) || (w.start - cur.span.end) <= gap;
                if adjacent {
                    cur.span.start = cur.span.start.min(w.start);
                    cur.span.end = cur.span.end.max(w.end);
                    if fused[i] > cur.score {
                        cur.score = fused[i];
                        cur.peak_window = i;
                    }
                } else {
                    ranges.push(*cur);
                    current = Some(MergedRange {
                        span: w,
                        peak_window: i,
                        score: fused[i],
                    });
                }
            }
        }
    }
    if let Some(cur) = current {
        ranges.push(cur);
    }

    ranges.sort_by(|a, b| cmp_desc(a.score, b.score));
    ranges.truncate(k);
    ranges
}

fn cmp_desc(a: f64, b: f64) -> Ordering {
    b.partial_cmp(&a).unwrap_or(Ordering::Equal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zscore_centers_and_scales() {
        let z = zscore(&[1.0, 2.0, 3.0]);
        let mean: f64 = z.iter().sum::<f64>() / 3.0;
        assert!(mean.abs() < 1e-9);
        // middle element sits at the mean → ~0
        assert!(z[1].abs() < 1e-9);
        assert!(z[0] < 0.0 && z[2] > 0.0);
    }

    #[test]
    fn zscore_degenerate_is_zero() {
        assert_eq!(zscore(&[5.0, 5.0, 5.0]), vec![0.0, 0.0, 0.0]);
        assert_eq!(zscore(&[7.0]), vec![0.0]);
        assert_eq!(zscore(&[]), Vec::<f64>::new());
    }

    #[test]
    fn fuse_skips_absent_channels() {
        let raw = ChannelRaw {
            video: Some(vec![0.0, 10.0]), // z = [-1, 1]
            audio: None,
            speech: None,
        };
        let f = fuse(2, &raw, Weights::default(), ActivationGate::disabled());
        assert!(f.z_audio.is_none());
        assert!(f.fused[1] > f.fused[0]);
        assert_eq!(f.applied.audio, 0.0); // absent channel → zero effective weight
        assert!(f.applied.video > 0.0);
    }

    #[test]
    fn confidence_is_top_mean() {
        // top-3 mean of z-scores; a lone spike is tempered by its neighbours.
        let c = channel_confidence(&[3.0, -1.0, 0.0, 1.0, 2.0]);
        assert!((c - (3.0 + 2.0 + 1.0) / 3.0).abs() < 1e-9);
        // fewer than 3 elements: mean of what's there.
        assert!((channel_confidence(&[4.0, 2.0]) - 3.0).abs() < 1e-9);
        assert_eq!(channel_confidence(&[]), 0.0);
    }

    #[test]
    fn gate_multiplier_ramps() {
        let g = ActivationGate { floor: 2.0, ramp: 1.0 };
        assert_eq!(g.multiplier(1.5), 0.0); // below floor → gated out
        assert_eq!(g.multiplier(2.0), 0.0); // at floor → still 0
        assert!((g.multiplier(2.5) - 0.5).abs() < 1e-9); // halfway up the ramp
        assert_eq!(g.multiplier(3.0), 1.0); // top of ramp → full
        assert_eq!(g.multiplier(9.0), 1.0); // clamped
        // hard step when ramp == 0
        let hard = ActivationGate { floor: 2.0, ramp: 0.0 };
        assert_eq!(hard.multiplier(1.99), 0.0);
        assert_eq!(hard.multiplier(2.0), 1.0);
        // disabled gate always passes
        assert_eq!(ActivationGate::disabled().multiplier(-100.0), 1.0);
    }

    #[test]
    fn gate_suppresses_flat_noise_channel() {
        // Video has a real, sustained hotspot (windows 4-6); audio is flat noise
        // with one lone spike. The gate should keep video at full weight and gate
        // audio toward 0 — its top-3 z-mean is diluted by the surrounding flatness.
        let raw = ChannelRaw {
            video: Some(vec![0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0]),
            audio: Some(vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.3]),
            speech: None,
        };
        let w = Weights { video: 1.0, audio: 1.0, speech: 0.0 };
        let gate = ActivationGate { floor: 1.0, ramp: 0.5 };
        let f = fuse(10, &raw, w, gate);
        // Video's sustained hotspot clears the floor; audio's lone spike doesn't.
        assert!((f.applied.video - 1.0).abs() < 1e-9);
        assert!(f.applied.audio < 0.5);
        // Video's hotspot still wins the peak.
        let peak = (0..10)
            .max_by(|&a, &b| f.fused[a].partial_cmp(&f.fused[b]).unwrap())
            .unwrap();
        assert!((4..=6).contains(&peak));
    }

    #[test]
    fn merge_coalesces_adjacent_windows() {
        // 4s windows, 2s stride → an overlapping grid where consecutive windows
        // always touch. Two high clusters (w0/w1 and w6/w7) separated by a
        // stretch of below-floor windows that must NOT bridge them.
        let windows: Vec<TimeSpan> = (0..8)
            .map(|i| TimeSpan::new(i as f64 * 2.0, i as f64 * 2.0 + 4.0))
            .collect();
        let fused = vec![3.0, 2.5, -1.0, -1.0, -1.0, -1.0, 4.0, 3.5];
        let ranges = merge_seeds(&windows, &fused, 5, 2.0, 0.0);

        // Two distinct ranges, despite the overlapping grid.
        assert_eq!(ranges.len(), 2);
        // Highest-scoring range first (peak at window 6, score 4.0).
        assert_eq!(ranges[0].score, 4.0);
        assert_eq!(ranges[0].peak_window, 6);
        assert_eq!(ranges[0].span, TimeSpan::new(12.0, 18.0)); // merges w6+w7
        // The other cluster merges w0+w1.
        let cluster = ranges.iter().find(|r| r.peak_window == 0).unwrap();
        assert_eq!(cluster.span, TimeSpan::new(0.0, 6.0));
    }

    #[test]
    fn score_floor_prevents_bridging() {
        // Same two clusters; with no floor (min_score very negative) the
        // overlapping middle windows chain everything into one range.
        let windows: Vec<TimeSpan> = (0..8)
            .map(|i| TimeSpan::new(i as f64 * 2.0, i as f64 * 2.0 + 4.0))
            .collect();
        let fused = vec![3.0, 2.5, -1.0, -1.0, -1.0, -1.0, 4.0, 3.5];
        let bridged = merge_seeds(&windows, &fused, 5, 2.0, f64::NEG_INFINITY);
        assert_eq!(bridged.len(), 1);
        assert_eq!(bridged[0].span, TimeSpan::new(0.0, 18.0));
    }
}
