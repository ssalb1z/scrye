//! Client for the Python inference service (the Rust ↔ Python boundary, §7).
//!
//! Rust extracts frames/audio with ffmpeg and passes *file paths* to the
//! service; the service reads them, runs the models, and returns vectors.
//! Control is JSON; vectors come back **packed** (base64 little-endian f32 +
//! shape) rather than as JSON float arrays — a long build embeds thousands of
//! 512/768-d vectors, and packing is far smaller and cheaper to parse (§7).
//! Video and audio are embedded in **batches** (one request per group of
//! windows) to amortize the per-call inference overhead.

use anyhow::{bail, Context, Result};
use base64::Engine;
use serde::{Deserialize, Serialize};

use crate::types::TimeSpan;

/// Which text encoder to embed a query with. Each channel lives in its own
/// space, so a query is embedded once per channel: SigLIP-text for the video
/// channel, CLAP-text for the audio channel, bge for the transcript channel.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextEncoder {
    SiglipText,
    ClapText,
    Bge,
}

#[derive(Debug, Serialize)]
pub struct EmbedTextRequest {
    pub texts: Vec<String>,
    pub encoder: TextEncoder,
}

/// One window's frames for the video channel. SigLIP embeds each frame and the
/// service mean-pools them into one window vector.
#[derive(Debug, Serialize)]
pub struct VideoWindow {
    pub frame_paths: Vec<String>,
    pub window: TimeSpan,
}

/// A batch of video windows to embed in one request.
#[derive(Debug, Serialize)]
pub struct EmbedVideoRequest {
    pub items: Vec<VideoWindow>,
}

/// A batch of per-window wav slices to embed in one request.
#[derive(Debug, Serialize)]
pub struct EmbedAudioRequest {
    pub wav_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct TranscribeRequest {
    /// Path to the full-audio wav.
    pub wav_path: String,
}

/// A vector matrix packed as a base64 little-endian f32 blob plus its `[rows,
/// cols]` shape. This is the shape of every `/embed/*` response.
#[derive(Debug, Deserialize)]
pub struct PackedMatrix {
    pub shape: [usize; 2],
    pub data: String,
}

impl PackedMatrix {
    /// Decode into one `Vec<f32>` per row, validating the byte count against
    /// the declared shape.
    pub fn into_rows(self) -> Result<Vec<Vec<f32>>> {
        let [rows, cols] = self.shape;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(self.data.as_bytes())
            .context("decoding base64 packed matrix")?;
        let expected = rows * cols * 4;
        if bytes.len() != expected {
            bail!(
                "packed matrix has {} bytes, expected {rows}x{cols}x4 = {expected}",
                bytes.len()
            );
        }
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = Vec::with_capacity(cols);
            for c in 0..cols {
                let off = (r * cols + c) * 4;
                row.push(f32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]));
            }
            out.push(row);
        }
        Ok(out)
    }
}

#[derive(Debug, Deserialize)]
pub struct Word {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Debug, Deserialize)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub words: Vec<Word>,
}

#[derive(Debug, Deserialize)]
pub struct TranscribeResponse {
    pub segments: Vec<Segment>,
}

/// The checkpoints the running service embeds with, by channel. Mirrors
/// `index::ModelIds`; kept separate so this wire module stays independent of
/// the index format. `#[serde(default)]` on the health field tolerates an older
/// service that doesn't report them.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct ServiceModels {
    pub video: String,
    pub audio: String,
    pub speech: String,
    pub whisper: String,
}

#[derive(Debug, Deserialize)]
pub struct Health {
    pub ok: bool,
    pub models_loaded: bool,
    /// Checkpoints the service is configured to use (absent on older servers).
    #[serde(default)]
    pub models: Option<ServiceModels>,
}

/// A thin HTTP client to the local inference service.
pub struct InferClient {
    base: String,
    agent: ureq::Agent,
}

impl InferClient {
    /// `base` is the service root, e.g. `http://127.0.0.1:8000`.
    pub fn new(base: impl Into<String>) -> Self {
        Self {
            base: base.into(),
            agent: ureq::AgentBuilder::new().build(),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base, path)
    }

    pub fn health(&self) -> anyhow::Result<Health> {
        Ok(self.agent.get(&self.url("/health")).call()?.into_json()?)
    }

    /// Embed each text with `req.encoder`, returning one vector per text.
    pub fn embed_text(&self, req: &EmbedTextRequest) -> Result<Vec<Vec<f32>>> {
        let packed: PackedMatrix = self
            .agent
            .post(&self.url("/embed/text"))
            .send_json(req)?
            .into_json()?;
        packed.into_rows()
    }

    /// Embed a batch of video windows, returning one pooled vector per window.
    pub fn embed_video(&self, req: &EmbedVideoRequest) -> Result<Vec<Vec<f32>>> {
        let packed: PackedMatrix = self
            .agent
            .post(&self.url("/embed/video"))
            .send_json(req)?
            .into_json()?;
        packed.into_rows()
    }

    /// Embed a batch of window wavs, returning one vector per wav.
    pub fn embed_audio(&self, req: &EmbedAudioRequest) -> Result<Vec<Vec<f32>>> {
        let packed: PackedMatrix = self
            .agent
            .post(&self.url("/embed/audio"))
            .send_json(req)?
            .into_json()?;
        packed.into_rows()
    }

    pub fn transcribe(&self, req: &TranscribeRequest) -> anyhow::Result<TranscribeResponse> {
        Ok(self
            .agent
            .post(&self.url("/transcribe"))
            .send_json(req)?
            .into_json()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_matrix_round_trips() {
        // Pack two 3-d rows the way the service does (little-endian f32).
        let rows = [[1.0f32, 2.0, 3.0], [-1.0, 0.5, 4.0]];
        let mut bytes = Vec::new();
        for r in &rows {
            for &x in r {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        let data = base64::engine::general_purpose::STANDARD.encode(&bytes);
        let packed = PackedMatrix {
            shape: [2, 3],
            data,
        };
        let got = packed.into_rows().unwrap();
        assert_eq!(got, vec![vec![1.0, 2.0, 3.0], vec![-1.0, 0.5, 4.0]]);
    }

    #[test]
    fn packed_matrix_rejects_wrong_length() {
        let data = base64::engine::general_purpose::STANDARD.encode([0u8; 8]);
        let packed = PackedMatrix {
            shape: [2, 3], // wants 24 bytes, only 8 present
            data,
        };
        assert!(packed.into_rows().is_err());
    }
}
