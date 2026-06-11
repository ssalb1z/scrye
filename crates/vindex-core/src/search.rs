//! Search orchestration: embed the query per channel, score each channel
//! against the index over the canonical window grid, fuse, and build ranked
//! ranges. The fusion + merge math lives in [`crate::fusion`]; this module
//! wires the channels to it.

use anyhow::{bail, Context, Result};
use ndarray::{Array1, Array2};

use crate::fusion::{fuse, merge_seeds, ChannelRaw, Weights};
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
}

impl Default for SearchParams {
    fn default() -> Self {
        Self {
            k: 5,
            weights: Weights::default(),
            gap: 2.0,
            seed_floor: 0.0,
        }
    }
}

/// Run a query against a loaded index.
pub fn search(
    index: &VideoIndex,
    client: &InferClient,
    query: &str,
    params: &SearchParams,
) -> Result<Vec<SearchHit>> {
    let n = index.windows.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    // Each channel lives in its own space → embed the query once per channel.
    let q_video = embed_query(client, TextEncoder::SiglipText, query)?;
    let s_video = cosine_rows(&index.video, &q_video)?;
    let q_audio = embed_query(client, TextEncoder::ClapText, query)?;
    let s_audio = cosine_rows(&index.audio, &q_audio)?;

    // Speech: score segments, then project onto the window grid (max over
    // overlapping segments). Windows with no overlapping speech get 0 (no
    // evidence). Skipped entirely when the index has no transcript.
    let mut best_seg = vec![None; n];
    let s_speech = if index.speech.nrows() > 0 {
        let q_speech = embed_query(client, TextEncoder::Bge, query)?;
        let seg_scores = cosine_rows(&index.speech, &q_speech)?;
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
    } else {
        None
    };

    let raw = ChannelRaw {
        video: Some(s_video),
        audio: Some(s_audio),
        speech: s_speech,
    };
    let fused = fuse(n, &raw, params.weights);
    let ranges = merge_seeds(
        &index.windows,
        &fused.fused,
        params.k,
        params.gap,
        params.seed_floor,
    );

    let hits = ranges
        .into_iter()
        .map(|r| {
            let pw = r.peak_window;
            let mut attribution = Vec::new();
            if let Some(z) = &fused.z_video {
                attribution.push(ChannelScore {
                    channel: Channel::Video,
                    z: z[pw],
                });
            }
            if let Some(z) = &fused.z_audio {
                attribution.push(ChannelScore {
                    channel: Channel::Audio,
                    z: z[pw],
                });
            }
            if let Some(z) = &fused.z_speech {
                attribution.push(ChannelScore {
                    channel: Channel::Speech,
                    z: z[pw],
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
        .collect();
    Ok(hits)
}

/// Embed a single query string with the given channel's text encoder.
fn embed_query(client: &InferClient, encoder: TextEncoder, query: &str) -> Result<Vec<f32>> {
    let resp = client.embed_text(&EmbedTextRequest {
        texts: vec![query.to_string()],
        encoder,
    })?;
    resp.vecs
        .into_iter()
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
