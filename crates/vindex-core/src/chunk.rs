//! ffmpeg/ffprobe orchestration: turn a video file into the per-window frame
//! and audio artifacts the inference service consumes.
//!
//! Strategy (DESIGN.md §4): the window grid *overlaps* (stride < window), so
//! frames are extracted **once globally** at a fixed fps; each window then
//! references the subset of frames whose timestamps fall inside it. Audio is
//! sliced per window (CLAP-ready 48 kHz mono), and a single full-length 16 kHz
//! mono wav is produced for Whisper.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};

use crate::types::TimeSpan;

/// Tunables for chunking a video.
#[derive(Debug, Clone, Copy)]
pub struct ChunkParams {
    pub window: f64,
    pub stride: f64,
    /// Target frames sampled per window; sets the global fps = this / window.
    pub frames_per_window: usize,
}

impl Default for ChunkParams {
    fn default() -> Self {
        Self {
            window: 4.0,
            stride: 2.0,
            frames_per_window: 4,
        }
    }
}

/// A planned window with its extracted artifacts.
#[derive(Debug, Clone)]
pub struct Window {
    pub span: TimeSpan,
    /// Frame image paths whose timestamps fall in `span`.
    pub frame_paths: Vec<PathBuf>,
    /// Per-window 48 kHz mono wav (for CLAP).
    pub wav_path: PathBuf,
}

/// The full result of chunking a video.
#[derive(Debug)]
pub struct Chunked {
    pub duration: f64,
    pub fps: f64,
    pub windows: Vec<Window>,
    /// Full-length 16 kHz mono wav (for Whisper).
    pub full_audio_wav: PathBuf,
}

/// Probe a video's duration in seconds via ffprobe.
pub fn probe_duration(input: &Path) -> Result<f64> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(input)
        .output()
        .context("failed to run ffprobe (is it installed and on PATH?)")?;
    if !output.status.success() {
        bail!(
            "ffprobe failed for {}: {}",
            input.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let text = String::from_utf8_lossy(&output.stdout);
    text.trim()
        .parse::<f64>()
        .with_context(|| format!("could not parse duration from ffprobe output: {text:?}"))
}

/// Compute the sliding-window grid covering `[0, duration)`.
///
/// Windows start at `0, stride, 2·stride, …` and each spans `window` seconds,
/// clamped to `duration`. A trailing sliver shorter than `min_window` is
/// dropped (the previous window already covers that region).
pub fn plan_windows(duration: f64, window: f64, stride: f64) -> Vec<TimeSpan> {
    const MIN_WINDOW: f64 = 0.5;
    assert!(window > 0.0 && stride > 0.0, "window and stride must be > 0");
    let mut windows = Vec::new();
    let mut start = 0.0;
    while start < duration {
        let end = (start + window).min(duration);
        if end - start >= MIN_WINDOW || windows.is_empty() {
            windows.push(TimeSpan::new(start, end));
        }
        start += stride;
    }
    windows
}

/// Run an ffmpeg invocation, surfacing stderr on failure.
fn run_ffmpeg(args: &[&str], context_paths: &[&Path]) -> Result<()> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);
    cmd.args(args);
    let output = cmd
        .output()
        .context("failed to run ffmpeg (is it installed and on PATH?)")?;
    if !output.status.success() {
        bail!(
            "ffmpeg failed (paths: {:?}): {}",
            context_paths,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(())
}

/// Extract frames globally at `fps` into `frames_dir`, returning each frame's
/// `(timestamp, path)` in time order.
fn extract_frames(input: &Path, frames_dir: &Path, fps: f64) -> Result<Vec<(f64, PathBuf)>> {
    std::fs::create_dir_all(frames_dir)
        .with_context(|| format!("creating frames dir {}", frames_dir.display()))?;
    let pattern = frames_dir.join("frame_%06d.jpg");
    // fps=R samples at t = 0, 1/R, 2/R, …; scale to height 224 (SigLIP input).
    let vf = format!("fps={fps},scale=-2:224");
    run_ffmpeg(
        &[
            "-i",
            &input.to_string_lossy(),
            "-vf",
            &vf,
            "-q:v",
            "3",
            &pattern.to_string_lossy(),
        ],
        &[input, frames_dir],
    )?;

    let mut frames: Vec<(f64, PathBuf)> = Vec::new();
    let mut entries: Vec<PathBuf> = std::fs::read_dir(frames_dir)
        .with_context(|| format!("reading frames dir {}", frames_dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "jpg"))
        .collect();
    entries.sort();
    for (i, path) in entries.into_iter().enumerate() {
        // frame i (0-indexed) was sampled at ~ i / fps seconds.
        frames.push((i as f64 / fps, path));
    }
    Ok(frames)
}

/// Slice `span` of `input`'s audio to a 48 kHz mono wav at `out`.
fn extract_window_audio(input: &Path, span: TimeSpan, out: &Path) -> Result<()> {
    run_ffmpeg(
        &[
            "-ss",
            &span.start.to_string(),
            "-i",
            &input.to_string_lossy(),
            "-t",
            &span.duration().to_string(),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "wav",
            &out.to_string_lossy(),
        ],
        &[input, out],
    )
}

/// Extract the full audio track as a 16 kHz mono wav (Whisper's native rate).
fn extract_full_audio(input: &Path, out: &Path) -> Result<()> {
    run_ffmpeg(
        &[
            "-i",
            &input.to_string_lossy(),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            &out.to_string_lossy(),
        ],
        &[input, out],
    )
}

/// Assign the globally-extracted frames to a window by timestamp.
///
/// `frame_ts` must be sorted ascending. Returns the frames in `[span.start,
/// span.end)`; if none fall in the window (e.g. a very short trailing window),
/// falls back to the single frame nearest the window center.
fn frames_for_window(
    span: TimeSpan,
    frame_ts: &[f64],
    frames: &[(f64, PathBuf)],
) -> Vec<PathBuf> {
    let lo = frame_ts.partition_point(|&t| t < span.start);
    let hi = frame_ts.partition_point(|&t| t < span.end);
    if lo < hi {
        return frames[lo..hi].iter().map(|(_, p)| p.clone()).collect();
    }
    // Fallback: the single frame nearest the window center.
    if frames.is_empty() {
        return Vec::new();
    }
    let center = span.center();
    let after = frame_ts.partition_point(|&t| t < center); // first frame >= center
    let nearest = if after == 0 {
        0
    } else if after >= frames.len() {
        frames.len() - 1
    } else if center - frame_ts[after - 1] <= frame_ts[after] - center {
        after - 1
    } else {
        after
    };
    vec![frames[nearest].1.clone()]
}

/// Chunk `input` into windows under `workdir` (caller owns/cleans `workdir`).
pub fn chunk(input: &Path, params: ChunkParams, workdir: &Path) -> Result<Chunked> {
    if !input.exists() {
        bail!("input video not found: {}", input.display());
    }
    let duration = probe_duration(input)?;
    let fps = params.frames_per_window as f64 / params.window;

    let frames_dir = workdir.join("frames");
    let frames = extract_frames(input, &frames_dir, fps)?;
    let frame_ts: Vec<f64> = frames.iter().map(|(t, _)| *t).collect();

    let full_audio_wav = workdir.join("full_16k.wav");
    extract_full_audio(input, &full_audio_wav)?;

    let wav_dir = workdir.join("wav");
    std::fs::create_dir_all(&wav_dir)
        .with_context(|| format!("creating wav dir {}", wav_dir.display()))?;

    let spans = plan_windows(duration, params.window, params.stride);
    let mut windows = Vec::with_capacity(spans.len());
    for (i, span) in spans.into_iter().enumerate() {
        let wav_path = wav_dir.join(format!("win_{i:06}.wav"));
        extract_window_audio(input, span, &wav_path)?;
        windows.push(Window {
            span,
            frame_paths: frames_for_window(span, &frame_ts, &frames),
            wav_path,
        });
    }

    Ok(Chunked {
        duration,
        fps,
        windows,
        full_audio_wav,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_windows_overlapping_grid() {
        // 10s video, 4s window, 2s stride.
        let w = plan_windows(10.0, 4.0, 2.0);
        let starts: Vec<f64> = w.iter().map(|s| s.start).collect();
        assert_eq!(starts, vec![0.0, 2.0, 4.0, 6.0, 8.0]);
        // last window clamps to duration
        assert_eq!(w.last().unwrap().end, 10.0);
        // earlier windows are full length
        assert_eq!(w[0], TimeSpan::new(0.0, 4.0));
    }

    #[test]
    fn plan_windows_drops_trailing_sliver() {
        // 8.2s: the window starting at 8.0 would be only 0.2s → dropped.
        let w = plan_windows(8.2, 4.0, 2.0);
        assert_eq!(w.last().unwrap().start, 6.0);
        assert!(w.iter().all(|s| s.duration() >= 0.5));
    }

    #[test]
    fn frames_assigned_by_timestamp() {
        let frames: Vec<(f64, PathBuf)> = (0..10)
            .map(|i| (i as f64, PathBuf::from(format!("f{i}.jpg"))))
            .collect();
        let ts: Vec<f64> = frames.iter().map(|(t, _)| *t).collect();
        // window [2,6) should pick frames at t=2,3,4,5
        let got = frames_for_window(TimeSpan::new(2.0, 6.0), &ts, &frames);
        assert_eq!(
            got,
            vec![
                PathBuf::from("f2.jpg"),
                PathBuf::from("f3.jpg"),
                PathBuf::from("f4.jpg"),
                PathBuf::from("f5.jpg"),
            ]
        );
    }

    #[test]
    fn frames_fallback_to_nearest_when_empty() {
        // Sparse frames (1 every 5s); a 1s window between them gets the nearest.
        let frames: Vec<(f64, PathBuf)> =
            vec![(0.0, "a.jpg".into()), (5.0, "b.jpg".into()), (10.0, "c.jpg".into())];
        let ts: Vec<f64> = frames.iter().map(|(t, _)| *t).collect();
        // center 4.25 → nearest is 5.0 (the later neighbor)
        let got = frames_for_window(TimeSpan::new(4.0, 4.5), &ts, &frames);
        assert_eq!(got, vec![PathBuf::from("b.jpg")]);
        // center 1.2 → nearest is 0.0 (the earlier neighbor; the bug fix)
        let got = frames_for_window(TimeSpan::new(1.0, 1.4), &ts, &frames);
        assert_eq!(got, vec![PathBuf::from("a.jpg")]);
    }
}
