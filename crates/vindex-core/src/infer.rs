//! Client for the Python inference service (the Rust ↔ Python boundary, §7).
//!
//! Rust extracts frames/audio with ffmpeg and passes *file paths* to the
//! service; the service reads them, runs the models, and returns vectors.
//! All requests/responses are JSON; this module defines that wire contract.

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

#[derive(Debug, Serialize)]
pub struct EmbedVideoRequest {
    /// Frame image paths for this window (a subset of the globally-extracted
    /// frames whose timestamps fall in the window). SigLIP embeds each and the
    /// service mean-pools them into one window vector.
    pub frame_paths: Vec<String>,
    pub window: TimeSpan,
}

#[derive(Debug, Serialize)]
pub struct EmbedAudioRequest {
    /// Path to the wav slice for this window.
    pub wav_path: String,
}

#[derive(Debug, Serialize)]
pub struct TranscribeRequest {
    /// Path to the full-audio wav.
    pub wav_path: String,
}

#[derive(Debug, Deserialize)]
pub struct EmbedVecResponse {
    pub vec: Vec<f32>,
}

#[derive(Debug, Deserialize)]
pub struct EmbedVecsResponse {
    pub vecs: Vec<Vec<f32>>,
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

#[derive(Debug, Deserialize)]
pub struct Health {
    pub ok: bool,
    pub models_loaded: bool,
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

    pub fn embed_text(&self, req: &EmbedTextRequest) -> anyhow::Result<EmbedVecsResponse> {
        Ok(self
            .agent
            .post(&self.url("/embed/text"))
            .send_json(req)?
            .into_json()?)
    }

    pub fn embed_video(&self, req: &EmbedVideoRequest) -> anyhow::Result<EmbedVecResponse> {
        Ok(self
            .agent
            .post(&self.url("/embed/video"))
            .send_json(req)?
            .into_json()?)
    }

    pub fn embed_audio(&self, req: &EmbedAudioRequest) -> anyhow::Result<EmbedVecResponse> {
        Ok(self
            .agent
            .post(&self.url("/embed/audio"))
            .send_json(req)?
            .into_json()?)
    }

    pub fn transcribe(&self, req: &TranscribeRequest) -> anyhow::Result<TranscribeResponse> {
        Ok(self
            .agent
            .post(&self.url("/transcribe"))
            .send_json(req)?
            .into_json()?)
    }
}
