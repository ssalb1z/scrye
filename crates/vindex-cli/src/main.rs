//! `vindex` — command-line entry point.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand};
use vindex_core::build::build_index;
use vindex_core::chunk::ChunkParams;
use vindex_core::fusion::Weights;
use vindex_core::index::VideoIndex;
use vindex_core::infer::InferClient;
use vindex_core::search::{search, SearchParams};
use vindex_core::types::format_timestamp;

const DEFAULT_INFER_URL: &str = "http://127.0.0.1:8000";

#[derive(Parser)]
#[command(name = "vindex", version, about = "Semantic search along a video timeline")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Build a searchable index from a video file.
    Build {
        /// Path to the input video (e.g. movie.mp4).
        input: PathBuf,
        /// Output index directory (default: <input>.vindex).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Window length in seconds.
        #[arg(long, default_value_t = 4.0)]
        window: f64,
        /// Window stride in seconds.
        #[arg(long, default_value_t = 2.0)]
        stride: f64,
        /// Frames sampled per window.
        #[arg(long, default_value_t = 4)]
        frames_per_window: usize,
        /// Skip the speech/transcript channel.
        #[arg(long)]
        no_speech: bool,
        /// Inference service base URL.
        #[arg(long, default_value = DEFAULT_INFER_URL)]
        infer_url: String,
    },
    /// Search an index for a natural-language query.
    Search {
        /// Path to the .vindex index directory.
        index: PathBuf,
        /// Natural-language query, e.g. "batman jumps off a roof".
        query: String,
        /// Number of result ranges.
        #[arg(short, long, default_value_t = 5)]
        k: usize,
        /// Video channel weight.
        #[arg(long, default_value_t = 1.0)]
        wv: f64,
        /// Audio channel weight.
        #[arg(long, default_value_t = 1.0)]
        wa: f64,
        /// Speech channel weight.
        #[arg(long, default_value_t = 1.0)]
        wt: f64,
        /// Max gap (seconds) for merging windows into one range (default: stride).
        #[arg(long)]
        gap: Option<f64>,
        /// Inference service base URL.
        #[arg(long, default_value = DEFAULT_INFER_URL)]
        infer_url: String,
    },
    /// Start (or foreground) the Python inference service.
    Serve {
        /// Address to bind, e.g. 127.0.0.1:8000.
        #[arg(long, default_value = "127.0.0.1:8000")]
        addr: String,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Build {
            input,
            out,
            window,
            stride,
            frames_per_window,
            no_speech,
            infer_url,
        } => build(
            input,
            out,
            window,
            stride,
            frames_per_window,
            no_speech,
            &infer_url,
        ),
        Command::Search {
            index,
            query,
            k,
            wv,
            wa,
            wt,
            gap,
            infer_url,
        } => run_search(index, query, k, [wv, wa, wt], gap, &infer_url),
        Command::Serve { addr } => {
            println!("serve: would launch the Python inference service on {addr}");
            println!("for now, start it manually: cd infer && .venv/bin/python server.py");
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build(
    input: PathBuf,
    out: Option<PathBuf>,
    window: f64,
    stride: f64,
    frames_per_window: usize,
    no_speech: bool,
    infer_url: &str,
) -> Result<()> {
    let out = out.unwrap_or_else(|| with_extension(&input, "vindex"));
    let client = InferClient::new(infer_url);
    ensure_service(&client, infer_url)?;

    let workdir = make_workdir("build")?;
    let params = ChunkParams {
        window,
        stride,
        frames_per_window,
    };
    let result = build_index(&input, params, &client, no_speech, &workdir, &|m| {
        println!("  {m}")
    });
    let _ = std::fs::remove_dir_all(&workdir); // best-effort cleanup

    let index = result?;
    index.save(&out)?;
    println!(
        "built index: {} windows, {} transcript segments → {}",
        index.windows.len(),
        index.speech_segments.len(),
        out.display()
    );
    Ok(())
}

fn run_search(
    index_dir: PathBuf,
    query: String,
    k: usize,
    [wv, wa, wt]: [f64; 3],
    gap: Option<f64>,
    infer_url: &str,
) -> Result<()> {
    let index = VideoIndex::load(&index_dir)
        .with_context(|| format!("loading index {}", index_dir.display()))?;
    let client = InferClient::new(infer_url);
    ensure_service(&client, infer_url)?;

    let params = SearchParams {
        k,
        weights: Weights {
            video: wv,
            audio: wa,
            speech: wt,
        },
        gap: gap.unwrap_or(index.meta.stride),
        seed_floor: 0.0,
    };
    let hits = search(&index, &client, &query, &params)?;

    if hits.is_empty() {
        println!("no matches");
        return Ok(());
    }
    for (rank, hit) in hits.iter().enumerate() {
        println!(
            "{}. {}–{}  (seek {})  score={:.2}",
            rank + 1,
            format_timestamp(hit.span.start),
            format_timestamp(hit.span.end),
            format_timestamp(hit.peak),
            hit.score,
        );
        let attr: Vec<String> = hit
            .attribution
            .iter()
            .map(|c| format!("{:?} {:+.1}z", c.channel, c.z))
            .collect();
        println!("     matched: {}", attr.join(", "));
        if let Some(snippet) = &hit.snippet {
            println!("     speech: \"{snippet}\"");
        }
    }
    Ok(())
}

/// Verify the inference service is reachable, with an actionable error if not.
fn ensure_service(client: &InferClient, url: &str) -> Result<()> {
    client.health().map_err(|e| {
        anyhow!(
            "inference service not reachable at {url}: {e}\n\
             start it with: cd infer && .venv/bin/python server.py"
        )
    })?;
    Ok(())
}

/// Create a fresh temp working directory for intermediate ffmpeg artifacts.
fn make_workdir(tag: &str) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("vindex_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("creating workdir {}", dir.display()))?;
    Ok(dir)
}

/// Return `path` with its extension replaced by `ext`.
fn with_extension(path: &Path, ext: &str) -> PathBuf {
    let mut p = path.to_path_buf();
    p.set_extension(ext);
    p
}
