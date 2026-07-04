//! The build pipeline: chunk a video, embed every window via the inference
//! service, transcribe + embed speech, and assemble a [`VideoIndex`].

use std::path::Path;

use anyhow::{bail, Context, Result};
use ndarray::Array2;

use crate::chunk::{chunk, ChunkParams};
use crate::index::{IndexMeta, ModelIds, SpeechSegment, VideoIndex, INDEX_VERSION};
use crate::infer::{
    self, EmbedAudioRequest, EmbedTextRequest, EmbedVideoRequest, InferClient, TextEncoder,
    TranscribeRequest, VideoWindow,
};
use crate::types::TimeSpan;

// Fallback checkpoint ids, used only if the service's /health doesn't report
// them (an older server); normally the index records what the service actually
// loaded. Keep in sync with infer/models.py.
pub const SIGLIP_CKPT: &str = "google/siglip-base-patch16-224";
pub const CLAP_CKPT: &str = "laion/clap-htsat-unfused";
pub const BGE_CKPT: &str = "BAAI/bge-small-en-v1.5";
pub const WHISPER_SIZE: &str = "small";

/// Whisper segments longer than this are split on word timestamps so transcript
/// ranges stay tight (DESIGN.md §3).
const MAX_SEGMENT_LEN: f64 = 10.0;

/// Windows embedded per inference request. Batching amortizes the per-call
/// overhead (one forward pass over the batch instead of one per window); kept
/// modest so a batch's frames don't blow the MPS memory budget.
const EMBED_BATCH: usize = 16;

/// Build an index from `input`, embedding each window through `client`.
/// Intermediate ffmpeg artifacts go under `workdir` (caller owns/cleans it).
/// `progress` receives coarse status messages.
pub fn build_index(
    input: &Path,
    chunk_params: ChunkParams,
    client: &InferClient,
    no_speech: bool,
    workdir: &Path,
    progress: &dyn Fn(&str),
) -> Result<VideoIndex> {
    progress(&format!("chunking {}", input.display()));
    let chunked = chunk(input, chunk_params, workdir)?;
    let n = chunked.windows.len();
    if n == 0 {
        bail!("no windows produced from {}", input.display());
    }

    progress(&format!("embedding {n} windows (video + audio)"));
    let mut video_rows: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut audio_rows: Vec<Vec<f32>> = Vec::with_capacity(n);
    for batch in chunked.windows.chunks(EMBED_BATCH) {
        let base = video_rows.len();
        let items: Vec<VideoWindow> = batch
            .iter()
            .map(|w| VideoWindow {
                frame_paths: w
                    .frame_paths
                    .iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect(),
                window: w.span,
            })
            .collect();
        let wav_paths: Vec<String> = batch
            .iter()
            .map(|w| w.wav_path.to_string_lossy().into_owned())
            .collect();
        let v = client
            .embed_video(&EmbedVideoRequest { items })
            .with_context(|| format!("embedding video windows {base}..{}", base + batch.len()))?;
        let a = client
            .embed_audio(&EmbedAudioRequest { wav_paths })
            .with_context(|| format!("embedding audio windows {base}..{}", base + batch.len()))?;
        if v.len() != batch.len() || a.len() != batch.len() {
            bail!(
                "service returned {} video / {} audio vectors for a batch of {}",
                v.len(),
                a.len(),
                batch.len()
            );
        }
        video_rows.extend(v);
        audio_rows.extend(a);
        progress(&format!("  embedded {}/{n}", video_rows.len()));
    }
    let dim_video = video_rows[0].len();
    let dim_audio = audio_rows[0].len();

    // Speech channel.
    let (speech, speech_segments, dim_speech) = if no_speech {
        (Array2::zeros((0, 0)), Vec::new(), 0)
    } else {
        progress("transcribing audio (Whisper)");
        let tr = client.transcribe(&TranscribeRequest {
            wav_path: chunked.full_audio_wav.to_string_lossy().into_owned(),
        })?;
        let units = split_segments(&tr.segments);
        if units.is_empty() {
            progress("  no speech detected");
            (Array2::zeros((0, 0)), Vec::new(), 0)
        } else {
            progress(&format!("embedding {} transcript segments (bge)", units.len()));
            let texts: Vec<String> = units.iter().map(|(_, t)| t.clone()).collect();
            let vecs = client.embed_text(&EmbedTextRequest {
                texts,
                encoder: TextEncoder::Bge,
            })?;
            let dim = vecs.first().context("empty bge response")?.len();
            let mat = stack(vecs, dim)?;
            let segs = units
                .into_iter()
                .map(|(span, text)| SpeechSegment { span, text })
                .collect();
            (mat, segs, dim)
        }
    };

    let windows: Vec<TimeSpan> = chunked.windows.iter().map(|w| w.span).collect();
    Ok(VideoIndex {
        meta: IndexMeta {
            version: INDEX_VERSION,
            window: chunk_params.window,
            stride: chunk_params.stride,
            dim_video,
            dim_audio,
            dim_speech,
            models: resolve_model_ids(client)?,
        },
        windows,
        video: stack(video_rows, dim_video)?,
        audio: stack(audio_rows, dim_audio)?,
        speech,
        speech_segments,
    })
}

/// Record the checkpoints the running service actually loaded (queried from
/// `/health`), so a later search can verify the query encoders match. Falls
/// back to the compiled-in defaults only if an older service doesn't report
/// them.
fn resolve_model_ids(client: &InferClient) -> Result<ModelIds> {
    let health = client.health().context("querying service /health for model ids")?;
    Ok(match health.models {
        Some(m) => ModelIds {
            video: m.video,
            audio: m.audio,
            speech: m.speech,
            whisper: m.whisper,
        },
        None => ModelIds {
            video: SIGLIP_CKPT.to_string(),
            audio: CLAP_CKPT.to_string(),
            speech: BGE_CKPT.to_string(),
            whisper: WHISPER_SIZE.to_string(),
        },
    })
}

/// Stack equal-length rows into an `[N, dim]` matrix.
fn stack(rows: Vec<Vec<f32>>, dim: usize) -> Result<Array2<f32>> {
    let n = rows.len();
    let mut flat = Vec::with_capacity(n * dim);
    for (i, r) in rows.into_iter().enumerate() {
        if r.len() != dim {
            bail!("row {i} has dim {}, expected {dim}", r.len());
        }
        flat.extend(r);
    }
    Array2::from_shape_vec((n, dim), flat).context("assembling embedding matrix")
}

/// Turn Whisper segments into transcript units, splitting any segment longer
/// than `MAX_SEGMENT_LEN` on its word timestamps.
fn split_segments(segments: &[infer::Segment]) -> Vec<(TimeSpan, String)> {
    let mut out = Vec::new();
    for seg in segments {
        let span = TimeSpan::new(seg.start, seg.end);
        if span.duration() <= MAX_SEGMENT_LEN || seg.words.is_empty() {
            let text = seg.text.trim().to_string();
            if !text.is_empty() {
                out.push((span, text));
            }
            continue;
        }
        // Greedily group words so each unit spans at most MAX_SEGMENT_LEN.
        let words = &seg.words;
        let mut i = 0;
        while i < words.len() {
            let start = words[i].start;
            let mut j = i;
            let mut text = String::new();
            while j < words.len() && words[j].end - start <= MAX_SEGMENT_LEN {
                text.push_str(&words[j].text);
                j += 1;
            }
            if j == i {
                // A single word longer than the cap — keep it on its own.
                text.push_str(&words[i].text);
                j = i + 1;
            }
            let end = words[j - 1].end;
            let trimmed = text.trim().to_string();
            if !trimmed.is_empty() {
                out.push((TimeSpan::new(start, end), trimmed));
            }
            i = j;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::{Segment, Word};

    fn word(start: f64, end: f64, text: &str) -> Word {
        Word {
            start,
            end,
            text: text.to_string(),
        }
    }

    #[test]
    fn short_segment_kept_whole() {
        let segs = vec![Segment {
            start: 1.0,
            end: 3.0,
            text: "hello there".into(),
            words: vec![],
        }];
        let out = split_segments(&segs);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].1, "hello there");
        assert_eq!(out[0].0, TimeSpan::new(1.0, 3.0));
    }

    #[test]
    fn long_segment_split_on_words() {
        // 14s segment, words every 2s → should split into two units of <=10s.
        let words: Vec<Word> = (0..7)
            .map(|k| word(k as f64 * 2.0, k as f64 * 2.0 + 2.0, &format!(" w{k}")))
            .collect();
        let segs = vec![Segment {
            start: 0.0,
            end: 14.0,
            text: "ignored when split".into(),
            words,
        }];
        let out = split_segments(&segs);
        assert!(out.len() >= 2, "expected a split, got {}", out.len());
        for (span, _) in &out {
            assert!(span.duration() <= MAX_SEGMENT_LEN + 1e-9);
        }
        // first unit starts at 0, last ends at 14
        assert_eq!(out.first().unwrap().0.start, 0.0);
        assert_eq!(out.last().unwrap().0.end, 14.0);
    }
}
