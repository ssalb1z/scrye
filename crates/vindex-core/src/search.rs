//! Search orchestration: embed the query per channel, score each channel
//! against the index over the canonical window grid, fuse, and build ranked
//! ranges. The fusion + merge math lives in [`crate::fusion`]; this module
//! wires the channels to it.

use std::cmp::Ordering;

use anyhow::{bail, Context, Result};
use ndarray::{Array1, Array2};

use crate::fusion::{
    channel_confidence, fuse, merge_seeds, zscore, ActivationGate, ChannelRaw, Weights,
};
use crate::index::VideoIndex;
use crate::infer::{EmbedTextRequest, InferClient, TextEncoder};
use crate::types::{Channel, ChannelScore, SearchHit};

/// Tunable parameters for a single search query.
#[derive(Debug, Clone, Copy)]
pub struct SearchParams {
    /// Number of result ranges to return.
    pub k: usize,
    /// Per-channel fusion weights.
    pub weights: Weights,
    /// Max gap (seconds) between windows that still merge into one range.
    pub gap: f64,
    /// Minimum fused score for a window to seed a range (keeps the seed pool
    /// sparse so overlapping low-score windows don't bridge separate hotspots).
    pub seed_floor: f64,
    /// Per-query activation gate: down-weights channels with no relevant signal
    /// so they can't z-score their way into the fused score as noise.
    pub gate: ActivationGate,
}

impl Default for SearchParams {
    fn default() -> Self {
        Self {
            k: 5,
            weights: Weights::default(),
            gap: 2.0,
            seed_floor: 0.0,
            gate: ActivationGate::disabled(),
        }
    }
}

/// Per-query channel scores on the canonical window grid, plus the best speech
/// segment per window (for snippets). This holds everything that depends on the
/// *query* but not on the fusion *weights* — so it can be computed once and
/// re-ranked under many weight presets (see [`rank`]). That split is what makes
/// the `vindex eval` fusion ablation cheap: the expensive part (embedding the
/// query per channel) happens once.
#[derive(Debug)]
pub struct ScoredQuery {
    /// Raw per-channel similarity on the window grid (absent channels are `None`).
    pub raw: ChannelRaw,
    /// Index of the best-matching speech segment per window (for snippets).
    pub best_seg: Vec<Option<usize>>,
}

/// Run a query against a loaded index.
pub fn search(
    index: &VideoIndex,
    client: &InferClient,
    query: &str,
    params: &SearchParams,
) -> Result<Vec<SearchHit>> {
    let scored = score_query(index, client, query)?;
    Ok(rank(index, &scored, params))
}

/// A query text embedded once per channel (each channel is its own space, so a
/// query is embedded separately for SigLIP-text / CLAP-text / bge). Reused
/// across many indices in a corpus search so the query is embedded only once.
struct QueryEmbedding {
    video: Vec<f32>,
    audio: Vec<f32>,
    /// Only embedded when at least one index has a transcript channel.
    speech: Option<Vec<f32>>,
}

/// Embed the query for each channel. `want_speech` controls whether the bge
/// (transcript) embedding is computed — skip it when no index has speech.
fn embed_query_channels(
    client: &InferClient,
    query: &str,
    want_speech: bool,
) -> Result<QueryEmbedding> {
    Ok(QueryEmbedding {
        video: embed_query(client, TextEncoder::SiglipText, query)?,
        audio: embed_query(client, TextEncoder::ClapText, query)?,
        speech: if want_speech {
            Some(embed_query(client, TextEncoder::Bge, query)?)
        } else {
            None
        },
    })
}

/// Score a pre-embedded query against one index over its window grid (pure
/// cosine math, no inference). Split out from [`score_query`] so a corpus search
/// can embed the query once and score every index against it.
fn score_index(index: &VideoIndex, q: &QueryEmbedding) -> Result<ScoredQuery> {
    let n = index.windows.len();
    if n == 0 {
        return Ok(ScoredQuery {
            raw: ChannelRaw::default(),
            best_seg: Vec::new(),
        });
    }
    let s_video = cosine_rows(&index.video, &q.video)?;
    let s_audio = cosine_rows(&index.audio, &q.audio)?;

    // Speech: score segments, then project onto the window grid (max over
    // overlapping segments). Windows with no overlapping speech get 0 (no
    // evidence). Skipped when this index has no transcript (or the query wasn't
    // embedded for speech).
    let mut best_seg = vec![None; n];
    let s_speech = match &q.speech {
        Some(q_speech) if index.speech.nrows() > 0 => {
            let seg_scores = cosine_rows(&index.speech, q_speech)?;
            let mut s = vec![0.0_f64; n];
            for (i, w) in index.windows.iter().enumerate() {
                for (j, seg) in index.speech_segments.iter().enumerate() {
                    if seg.span.overlaps(w) && (best_seg[i].is_none() || seg_scores[j] > s[i]) {
                        s[i] = seg_scores[j];
                        best_seg[i] = Some(j);
                    }
                }
            }
            Some(s)
        }
        _ => None,
    };

    Ok(ScoredQuery {
        raw: ChannelRaw {
            video: Some(s_video),
            audio: Some(s_audio),
            speech: s_speech,
        },
        best_seg,
    })
}

/// Embed the query per channel and score it against the index over the window
/// grid. This is the inference-bound half of [`search`]; the weight-dependent
/// half is [`rank`].
pub fn score_query(index: &VideoIndex, client: &InferClient, query: &str) -> Result<ScoredQuery> {
    let q = embed_query_channels(client, query, index.speech.nrows() > 0)?;
    score_index(index, &q)
}

/// Fuse a [`ScoredQuery`] under the given weights and build ranked ranges. Pure
/// math (no inference), so it's cheap to call repeatedly with different weights.
pub fn rank(index: &VideoIndex, scored: &ScoredQuery, params: &SearchParams) -> Vec<SearchHit> {
    let n = index.windows.len();
    if n == 0 {
        return Vec::new();
    }
    let best_seg = &scored.best_seg;
    let fused = fuse(n, &scored.raw, params.weights, params.gate);
    let ranges = merge_seeds(
        &index.windows,
        &fused.fused,
        params.k,
        params.gap,
        params.seed_floor,
    );

    ranges
        .into_iter()
        .map(|r| {
            let pw = r.peak_window;
            let mut attribution = Vec::new();
            if let Some(z) = &fused.z_video {
                attribution.push(ChannelScore {
                    channel: Channel::Video,
                    z: z[pw],
                    weight: fused.applied.video,
                });
            }
            if let Some(z) = &fused.z_audio {
                attribution.push(ChannelScore {
                    channel: Channel::Audio,
                    z: z[pw],
                    weight: fused.applied.audio,
                });
            }
            if let Some(z) = &fused.z_speech {
                attribution.push(ChannelScore {
                    channel: Channel::Speech,
                    z: z[pw],
                    weight: fused.applied.speech,
                });
            }
            let snippet = best_seg[pw].map(|j| index.speech_segments[j].text.clone());
            SearchHit {
                span: r.span,
                peak: index.windows[pw].center(),
                score: r.score,
                attribution,
                snippet,
            }
        })
        .collect()
}

/// One indexed video in a corpus search, paired with a label for its results.
pub struct CorpusIndex<'a> {
    pub label: String,
    pub index: &'a VideoIndex,
}

/// A corpus hit: a [`SearchHit`] plus the label of the video it came from.
#[derive(Debug)]
pub struct CorpusHit {
    pub video: String,
    pub hit: SearchHit,
}

/// Moment retrieval ranked across many videos (e.g. every episode in a series).
///
/// Unlike per-video [`search`], each channel's scores are z-normalized over the
/// **whole corpus** (all windows of all videos pooled), not per video. This is
/// what makes scores comparable across episodes: a moment's z reflects how far
/// it stands out across the entire series. Per-video z would instead put every
/// episode's top window at ~the same +2σ regardless of whether the query is
/// actually relevant to it, so irrelevant episodes would surface spurious hits
/// at competitive scores. The activation gate is likewise computed corpus-wide.
///
/// Ranges are still merged *within* each video (windows can't span a video
/// boundary), then all ranges are ranked globally and truncated to `k`. The
/// query is embedded once and scored against every index.
///
/// This loads and scores every index in memory — fine for a series (tens of
/// episodes); a library-scale corpus would want an ANN index instead.
pub fn search_corpus(
    corpus: &[CorpusIndex],
    client: &InferClient,
    query: &str,
    params: &SearchParams,
) -> Result<Vec<CorpusHit>> {
    if corpus.is_empty() {
        return Ok(Vec::new());
    }
    let want_speech = corpus.iter().any(|c| c.index.speech.nrows() > 0);
    let q = embed_query_channels(client, query, want_speech)?;
    let scored: Vec<ScoredQuery> = corpus
        .iter()
        .map(|c| score_index(c.index, &q))
        .collect::<Result<_>>()?;

    // Corpus-level z per channel: pool raw scores across all videos, normalize
    // once, split back per video. Each channel's corpus-wide confidence drives a
    // single gate multiplier applied uniformly across the corpus.
    let (zv, cv) = pool_channel(scored.iter().map(|s| &s.raw.video));
    let (za, ca) = pool_channel(scored.iter().map(|s| &s.raw.audio));
    let (zt, ct) = pool_channel(scored.iter().map(|s| &s.raw.speech));
    let applied = Weights {
        video: gated(params.weights.video, cv, params.gate),
        audio: gated(params.weights.audio, ca, params.gate),
        speech: gated(params.weights.speech, ct, params.gate),
    };

    let mut hits: Vec<CorpusHit> = Vec::new();
    for (ci, c) in corpus.iter().enumerate() {
        let index = c.index;
        let n = index.windows.len();
        if n == 0 {
            continue;
        }
        // Fuse this video's slice of the corpus-normalized z-scores.
        let mut fused = vec![0.0_f64; n];
        for (w, f) in fused.iter_mut().enumerate() {
            if let Some(z) = &zv[ci] {
                *f += applied.video * z[w];
            }
            if let Some(z) = &za[ci] {
                *f += applied.audio * z[w];
            }
            if let Some(z) = &zt[ci] {
                *f += applied.speech * z[w];
            }
        }
        let ranges = merge_seeds(
            &index.windows,
            &fused,
            params.k,
            params.gap,
            params.seed_floor,
        );
        for r in ranges {
            let pw = r.peak_window;
            let mut attribution = Vec::new();
            let mut push = |channel, z: &Option<Vec<f64>>, weight| {
                if let Some(z) = z {
                    attribution.push(ChannelScore {
                        channel,
                        z: z[pw],
                        weight,
                    });
                }
            };
            push(Channel::Video, &zv[ci], applied.video);
            push(Channel::Audio, &za[ci], applied.audio);
            push(Channel::Speech, &zt[ci], applied.speech);
            let snippet = scored[ci].best_seg[pw].map(|j| index.speech_segments[j].text.clone());
            hits.push(CorpusHit {
                video: c.label.clone(),
                hit: SearchHit {
                    span: r.span,
                    peak: index.windows[pw].center(),
                    score: r.score,
                    attribution,
                    snippet,
                },
            });
        }
    }
    hits.sort_by(|a, b| b.hit.score.partial_cmp(&a.hit.score).unwrap_or(Ordering::Equal));
    hits.truncate(params.k);
    Ok(hits)
}

/// Pool one channel's per-video raw scores, z-score the concatenation, and split
/// it back into per-video z-vectors (`None` where a video lacks the channel).
/// Returns the per-video z plus the channel's corpus-wide confidence (`None` if
/// no video has the channel at all).
fn pool_channel<'a>(
    raws: impl Iterator<Item = &'a Option<Vec<f64>>>,
) -> (Vec<Option<Vec<f64>>>, Option<f64>) {
    let raws: Vec<&Option<Vec<f64>>> = raws.collect();
    let mut flat: Vec<f64> = Vec::new();
    for v in raws.iter().copied().flatten() {
        flat.extend_from_slice(v);
    }
    if flat.is_empty() {
        return (vec![None; raws.len()], None);
    }
    let z = zscore(&flat);
    let conf = channel_confidence(&z);
    let mut out: Vec<Option<Vec<f64>>> = Vec::with_capacity(raws.len());
    let mut off = 0usize;
    for r in &raws {
        match r {
            Some(v) => {
                let len = v.len();
                out.push(Some(z[off..off + len].to_vec()));
                off += len;
            }
            None => out.push(None),
        }
    }
    (out, Some(conf))
}

/// Effective weight for a corpus channel: base weight scaled by the gate's
/// confidence multiplier (0 if the channel is absent corpus-wide).
fn gated(base: f64, confidence: Option<f64>, gate: ActivationGate) -> f64 {
    match confidence {
        Some(c) => base * gate.multiplier(c),
        None => 0.0,
    }
}

/// Embed a single query string with the given channel's text encoder.
fn embed_query(client: &InferClient, encoder: TextEncoder, query: &str) -> Result<Vec<f32>> {
    let vecs = client.embed_text(&EmbedTextRequest {
        texts: vec![query.to_string()],
        encoder,
    })?;
    vecs.into_iter()
        .next()
        .context("inference service returned no text embedding")
}

/// Cosine similarity of `q` against every row of `mat`. Both are L2-normalized
/// at index/query time, so this is just a matrix-vector product.
fn cosine_rows(mat: &Array2<f32>, q: &[f32]) -> Result<Vec<f64>> {
    if mat.ncols() != q.len() {
        bail!(
            "embedding dim mismatch: index has {}, query has {} (rebuild the index?)",
            mat.ncols(),
            q.len()
        );
    }
    let qv = Array1::from_vec(q.to_vec());
    Ok(mat.dot(&qv).iter().map(|&x| x as f64).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_channel_normalizes_across_videos() {
        // Two videos; pooling concatenates then z-scores the whole thing, so a
        // video whose raw scores are uniformly low ends up with low z — the
        // cross-video signal per-video z would erase.
        let v0 = Some(vec![0.0, 0.0]); // low everywhere
        let v1 = Some(vec![10.0, 12.0]); // high — the relevant video
        let raws = [v0, v1];
        let (z, conf) = pool_channel(raws.iter());
        assert_eq!(z.len(), 2);
        let z0 = z[0].as_ref().unwrap();
        let z1 = z[1].as_ref().unwrap();
        assert_eq!(z0.len(), 2);
        assert_eq!(z1.len(), 2);
        // The high video's windows outscore the low video's after pooling.
        assert!(z1.iter().all(|&x| x > 0.0));
        assert!(z0.iter().all(|&x| x < 0.0));
        // Confidence is the top-mean of the pooled z (a real hotspot present).
        assert!(conf.unwrap() > 0.0);
        // Split is consistent with z-scoring the raw concatenation.
        let expect = zscore(&[0.0, 0.0, 10.0, 12.0]);
        assert_eq!([z0.as_slice(), z1.as_slice()].concat(), expect);
    }

    #[test]
    fn pool_channel_handles_absent_channel() {
        // Middle video lacks the channel (e.g. no transcript) → stays None; the
        // others are pooled over their present scores only.
        let raws = [Some(vec![1.0, 3.0]), None, Some(vec![5.0])];
        let (z, conf) = pool_channel(raws.iter());
        assert!(z[0].is_some());
        assert!(z[1].is_none());
        assert!(z[2].is_some());
        assert_eq!(z[0].as_ref().unwrap().len(), 2);
        assert_eq!(z[2].as_ref().unwrap().len(), 1);
        assert!(conf.is_some());
    }

    #[test]
    fn pool_channel_all_absent_is_none() {
        let raws: [Option<Vec<f64>>; 3] = [None, None, None];
        let (z, conf) = pool_channel(raws.iter());
        assert_eq!(z.len(), 3);
        assert!(z.iter().all(|s| s.is_none()));
        assert!(conf.is_none());
    }

    #[test]
    fn gated_zeroes_absent_channel() {
        let gate = ActivationGate::disabled();
        assert_eq!(gated(1.0, None, gate), 0.0);
        assert_eq!(gated(0.3, Some(5.0), gate), 0.3); // disabled gate → full weight
    }
}
