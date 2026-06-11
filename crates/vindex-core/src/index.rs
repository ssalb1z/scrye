//! On-disk index format.
//!
//! An index lives in a `<name>.vindex/` directory:
//!   - `index.safetensors` — the `video` / `audio` / `speech` matrices
//!     (read/written natively by both Rust and the Python service).
//!   - `index.json` — this sidecar: window/segment timestamps, transcript text,
//!     and model/version metadata.
//!
//! Serialization is wired up in step 3; the types and layout are fixed now so
//! the build and search pipelines can be written against them.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use ndarray::Array2;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};

use crate::types::TimeSpan;

const TENSORS_FILE: &str = "index.safetensors";
const SIDECAR_FILE: &str = "index.json";

/// Bumped whenever the on-disk layout changes; a stale index is rejected.
pub const INDEX_VERSION: u32 = 1;

/// Exact model identifiers an index was built with (stored for compatibility
/// checks — searching with different encoders than were indexed is invalid).
/// Each model provides both its modality encoder and the matching text tower.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelIds {
    /// SigLIP checkpoint — video frames + the video-channel text tower.
    pub video: String,
    /// CLAP checkpoint — audio + the audio-channel text tower.
    pub audio: String,
    /// bge checkpoint — transcript text.
    pub speech: String,
    /// Whisper size used for transcription.
    pub whisper: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexMeta {
    pub version: u32,
    pub window: f64,
    pub stride: f64,
    /// Embedding dim of the video (SigLIP) space.
    pub dim_video: usize,
    /// Embedding dim of the audio (CLAP) space.
    pub dim_audio: usize,
    /// Embedding dim of the speech (bge) space.
    pub dim_speech: usize,
    pub models: ModelIds,
}

/// One transcript unit (a Whisper utterance, possibly split if it was long).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechSegment {
    pub span: TimeSpan,
    pub text: String,
}

/// A fully loaded index, ready to search.
#[derive(Debug)]
pub struct VideoIndex {
    pub meta: IndexMeta,
    /// The canonical window grid (video and audio share it).
    pub windows: Vec<TimeSpan>,
    /// `[N_windows, dim_lb]`
    pub video: Array2<f32>,
    /// `[N_windows, dim_lb]`
    pub audio: Array2<f32>,
    /// `[N_segments, dim_bge]`
    pub speech: Array2<f32>,
    /// Aligned with `speech` rows.
    pub speech_segments: Vec<SpeechSegment>,
}

/// JSON sidecar holding everything that isn't a vector matrix.
#[derive(Debug, Serialize, Deserialize)]
struct Sidecar {
    meta: IndexMeta,
    windows: Vec<TimeSpan>,
    speech_segments: Vec<SpeechSegment>,
}

/// Serialize an `[N, D]` f32 matrix to little-endian bytes (safetensors is
/// little-endian; we write explicitly so the file is portable regardless of
/// host endianness).
fn matrix_to_le_bytes(m: &Array2<f32>) -> Vec<u8> {
    let std = m.as_standard_layout(); // row-major contiguous
    let flat = std.as_slice().expect("standard layout is contiguous");
    let mut out = Vec::with_capacity(flat.len() * 4);
    for &x in flat {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Read a 2-D f32 tensor back into an `Array2`.
fn tensor_to_matrix(name: &str, t: &TensorView) -> Result<Array2<f32>> {
    if t.dtype() != Dtype::F32 {
        bail!("tensor {name:?} has dtype {:?}, expected F32", t.dtype());
    }
    let shape = t.shape();
    if shape.len() != 2 {
        bail!("tensor {name:?} has shape {shape:?}, expected 2-D");
    }
    let data = t.data();
    let mut flat = Vec::with_capacity(data.len() / 4);
    for chunk in data.chunks_exact(4) {
        flat.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Array2::from_shape_vec((shape[0], shape[1]), flat)
        .with_context(|| format!("reshaping tensor {name:?} to {shape:?}"))
}

impl VideoIndex {
    /// Write the index to `dir` (creating it): `index.safetensors` for the three
    /// matrices, `index.json` for timestamps/text/metadata.
    pub fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating index dir {}", dir.display()))?;

        // Owned byte buffers must outlive the TensorViews that borrow them.
        let v = matrix_to_le_bytes(&self.video);
        let a = matrix_to_le_bytes(&self.audio);
        let s = matrix_to_le_bytes(&self.speech);
        let tensors: HashMap<String, TensorView> = HashMap::from([
            (
                "video".to_string(),
                TensorView::new(Dtype::F32, vec![self.video.nrows(), self.video.ncols()], &v)?,
            ),
            (
                "audio".to_string(),
                TensorView::new(Dtype::F32, vec![self.audio.nrows(), self.audio.ncols()], &a)?,
            ),
            (
                "speech".to_string(),
                TensorView::new(Dtype::F32, vec![self.speech.nrows(), self.speech.ncols()], &s)?,
            ),
        ]);
        let bytes = safetensors::serialize(&tensors, &None)
            .context("serializing index tensors")?;
        std::fs::write(dir.join(TENSORS_FILE), bytes)
            .with_context(|| format!("writing {TENSORS_FILE}"))?;

        let sidecar = Sidecar {
            meta: self.meta.clone(),
            windows: self.windows.clone(),
            speech_segments: self.speech_segments.clone(),
        };
        let json = serde_json::to_vec_pretty(&sidecar).context("serializing index sidecar")?;
        std::fs::write(dir.join(SIDECAR_FILE), json)
            .with_context(|| format!("writing {SIDECAR_FILE}"))?;
        Ok(())
    }

    /// Load an index from `dir`, verifying `INDEX_VERSION` and internal shapes.
    pub fn load(dir: &Path) -> Result<Self> {
        let json = std::fs::read(dir.join(SIDECAR_FILE))
            .with_context(|| format!("reading {} (is this a .vindex dir?)", SIDECAR_FILE))?;
        let sidecar: Sidecar = serde_json::from_slice(&json).context("parsing index sidecar")?;
        if sidecar.meta.version != INDEX_VERSION {
            bail!(
                "index version {} != supported {} — rebuild the index",
                sidecar.meta.version,
                INDEX_VERSION
            );
        }

        let buffer = std::fs::read(dir.join(TENSORS_FILE))
            .with_context(|| format!("reading {TENSORS_FILE}"))?;
        let st = SafeTensors::deserialize(&buffer).context("parsing index tensors")?;
        let video = tensor_to_matrix("video", &st.tensor("video")?)?;
        let audio = tensor_to_matrix("audio", &st.tensor("audio")?)?;
        let speech = tensor_to_matrix("speech", &st.tensor("speech")?)?;

        // Cross-check shapes against the sidecar so a corrupt/mismatched index
        // fails loudly here rather than producing garbage during search.
        let n = sidecar.windows.len();
        let m = sidecar.speech_segments.len();
        let meta = &sidecar.meta;
        for (name, rows, cols, want_rows, want_cols) in [
            ("video", video.nrows(), video.ncols(), n, meta.dim_video),
            ("audio", audio.nrows(), audio.ncols(), n, meta.dim_audio),
            ("speech", speech.nrows(), speech.ncols(), m, meta.dim_speech),
        ] {
            if rows != want_rows || cols != want_cols {
                bail!(
                    "{name} matrix is {rows}x{cols}, expected {want_rows}x{want_cols}",
                );
            }
        }

        Ok(VideoIndex {
            meta: sidecar.meta,
            windows: sidecar.windows,
            video,
            audio,
            speech,
            speech_segments: sidecar.speech_segments,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn sample_index() -> VideoIndex {
        VideoIndex {
            meta: IndexMeta {
                version: INDEX_VERSION,
                window: 4.0,
                stride: 2.0,
                dim_video: 3,
                dim_audio: 2,
                dim_speech: 2,
                models: ModelIds {
                    video: "siglip".into(),
                    audio: "clap".into(),
                    speech: "bge".into(),
                    whisper: "small".into(),
                },
            },
            windows: vec![TimeSpan::new(0.0, 4.0), TimeSpan::new(2.0, 6.0)],
            video: array![[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            audio: array![[1.0, 2.0], [3.0, 4.0]],
            speech: array![[9.0, 8.0]],
            speech_segments: vec![SpeechSegment {
                span: TimeSpan::new(1.0, 3.0),
                text: "hello world".into(),
            }],
        }
    }

    #[test]
    fn round_trip() {
        let dir = std::env::temp_dir().join(format!("vindex_idx_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let idx = sample_index();
        idx.save(&dir).unwrap();
        let back = VideoIndex::load(&dir).unwrap();

        assert_eq!(back.windows, idx.windows);
        assert_eq!(back.video, idx.video);
        assert_eq!(back.audio, idx.audio);
        assert_eq!(back.speech, idx.speech);
        assert_eq!(back.speech_segments[0].text, "hello world");
        assert_eq!(back.meta.dim_video, 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn empty_speech_channel_round_trips() {
        let dir = std::env::temp_dir().join(format!("vindex_idx_empty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut idx = sample_index();
        idx.speech = Array2::<f32>::zeros((0, 2)); // no transcript
        idx.speech_segments.clear();
        idx.save(&dir).unwrap();
        let back = VideoIndex::load(&dir).unwrap();
        assert_eq!(back.speech.nrows(), 0);
        assert!(back.speech_segments.is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rejects_stale_version() {
        let dir = std::env::temp_dir().join(format!("vindex_idx_stale_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // Write an index whose sidecar claims a future version.
        let mut idx = sample_index();
        idx.meta.version = INDEX_VERSION + 1;
        idx.save(&dir).unwrap();
        let err = VideoIndex::load(&dir).unwrap_err();
        assert!(err.to_string().contains("version"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
