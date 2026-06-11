//! Exercise the ffmpeg chunking pipeline against a real file.
//!
//!   cargo run --example chunk_demo -- <video> <workdir>

use std::path::Path;

use vindex_core::chunk::{chunk, ChunkParams};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: chunk_demo <video> <workdir>");
        std::process::exit(2);
    }
    let input = Path::new(&args[1]);
    let workdir = Path::new(&args[2]);
    std::fs::create_dir_all(workdir)?;

    let result = chunk(input, ChunkParams::default(), workdir)?;
    println!(
        "duration={:.2}s  fps={}  windows={}",
        result.duration,
        result.fps,
        result.windows.len()
    );
    println!("full audio: {}", result.full_audio_wav.display());
    let total_frames: usize = result.windows.iter().map(|w| w.frame_paths.len()).sum();
    println!("frame refs across windows: {total_frames}");
    for (i, w) in result.windows.iter().enumerate().take(4) {
        println!(
            "  win {i}: [{:.1},{:.1}) frames={} wav_exists={}",
            w.span.start,
            w.span.end,
            w.frame_paths.len(),
            w.wav_path.exists()
        );
    }
    Ok(())
}
