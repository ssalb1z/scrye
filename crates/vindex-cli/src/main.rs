//! `vindex` — command-line entry point.

mod service;

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use vindex_core::build::build_index;
use vindex_core::chunk::ChunkParams;
use vindex_core::eval::{best_iou_at_n, RecallConfig, RecallTally};
use vindex_core::fusion::{channel_confidence, zscore, ActivationGate, Weights};
use vindex_core::index::{ModelIds, VideoIndex};
use vindex_core::infer::{Health, InferClient};
use vindex_core::search::{rank, score_query, search, search_corpus, CorpusIndex, SearchParams};
use vindex_core::types::{format_timestamp, TimeSpan};

const DEFAULT_INFER_URL: &str = "http://127.0.0.1:8000";

// Activation-gate defaults (DESIGN §10). A channel's per-query confidence (mean of
// its top z-scores) scales its fusion weight, ramping 0→1 between `floor` and
// `floor + ramp`. Tuned on the Charades/QVHighlights evals: a conservative floor
// suppresses a channel that's pure z-score noise for a query (especially speech on
// non-speech queries, whose confidence runs ~0.6 below video/audio) while leaving
// real matches intact — higher floors (≥1.4) start gating real video signal too,
// since the channels' confidence distributions overlap. See `--act-floor` /
// `--act-ramp` to override, `--no-gate` to disable.
const DEFAULT_ACT_FLOOR: f64 = 1.0;
const DEFAULT_ACT_RAMP: f64 = 0.5;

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
    /// Search a natural-language query. The path may be a single `.vindex`
    /// directory, or a directory containing several `<name>.vindex/` indices —
    /// in which case moments are ranked across all of them (e.g. a whole series).
    Search {
        /// Path to a `.vindex` index, or a directory of them (a corpus).
        index: PathBuf,
        /// Natural-language query, e.g. "batman jumps off a roof".
        query: String,
        /// Number of result ranges.
        #[arg(short, long, default_value_t = 5)]
        k: usize,
        /// Video channel weight.
        #[arg(long, default_value_t = 1.0)]
        wv: f64,
        /// Audio channel weight (down-weighted by default; see DESIGN §10).
        #[arg(long, default_value_t = 0.3)]
        wa: f64,
        /// Speech channel weight (down-weighted by default; the activation gate
        /// suppresses it further on non-speech queries).
        #[arg(long, default_value_t = 0.3)]
        wt: f64,
        /// Max gap (seconds) for merging windows into one range (default: stride).
        #[arg(long)]
        gap: Option<f64>,
        /// Activation-gate floor: confidence below which a channel is gated out.
        #[arg(long, default_value_t = DEFAULT_ACT_FLOOR)]
        act_floor: f64,
        /// Activation-gate ramp width (confidence span over which weight goes 0→1).
        #[arg(long, default_value_t = DEFAULT_ACT_RAMP)]
        act_ramp: f64,
        /// Disable the per-channel activation gate (plain weighted fusion).
        #[arg(long)]
        no_gate: bool,
        /// Inference service base URL.
        #[arg(long, default_value = DEFAULT_INFER_URL)]
        infer_url: String,
    },
    /// Evaluate retrieval quality against a benchmark manifest (VMR / temporal
    /// grounding). Builds/caches one index per video, then sweeps fusion-weight
    /// presets so you can see whether multi-channel fusion beats single channels.
    Eval {
        /// JSONL manifest: one object per query with
        /// `{video, query, spans:[[start,end],...], duration?}`.
        /// See eval/DATASETS.md for how to generate one per benchmark.
        manifest: PathBuf,
        /// Root directory that relative `video` paths in the manifest resolve against.
        #[arg(long, default_value = ".")]
        videos: PathBuf,
        /// Directory to cache built indices in (built once per video, reused).
        #[arg(long)]
        cache: Option<PathBuf>,
        /// Rebuild indices even if a cached one exists.
        #[arg(long)]
        rebuild: bool,
        /// Evaluate only the first N manifest entries (quick smoke runs).
        #[arg(long)]
        limit: Option<usize>,
        /// Fusion preset(s) to compare, each `label=wv,wa,wt` (repeatable).
        /// Defaults to a video/audio/speech/va/all ablation.
        #[arg(long = "preset")]
        presets: Vec<String>,
        /// Top-k predictions to score (must cover the largest R@n; default 5).
        #[arg(short, long, default_value_t = 5)]
        k: usize,
        /// Max gap (seconds) for merging windows into one range (default: stride).
        #[arg(long)]
        gap: Option<f64>,
        /// Seed-floor for range construction.
        #[arg(long, default_value_t = 0.0)]
        seed_floor: f64,
        /// Activation-gate floor: confidence below which a channel is gated out.
        #[arg(long, default_value_t = DEFAULT_ACT_FLOOR)]
        act_floor: f64,
        /// Activation-gate ramp width (confidence span over which weight goes 0→1).
        #[arg(long, default_value_t = DEFAULT_ACT_RAMP)]
        act_ramp: f64,
        /// Disable the per-channel activation gate (plain weighted fusion).
        #[arg(long)]
        no_gate: bool,
        /// Write the full results (per-preset metrics) to this JSON file.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Dump per-query top-1/top-5 IoU for every preset (JSONL) for offline
        /// subset analysis (e.g. which query types a channel helps on).
        #[arg(long = "per-query")]
        per_query: Option<PathBuf>,
        // Build parameters (must match across a cache dir; baked into cache keys).
        /// Window length in seconds.
        #[arg(long, default_value_t = 4.0)]
        window: f64,
        /// Window stride in seconds.
        #[arg(long, default_value_t = 2.0)]
        stride: f64,
        /// Frames sampled per window.
        #[arg(long, default_value_t = 4)]
        frames_per_window: usize,
        /// Skip the speech/transcript channel when building.
        #[arg(long)]
        no_speech: bool,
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
            act_floor,
            act_ramp,
            no_gate,
            infer_url,
        } => run_search(
            index,
            query,
            k,
            [wv, wa, wt],
            gap,
            make_gate(act_floor, act_ramp, no_gate),
            &infer_url,
        ),
        Command::Eval {
            manifest,
            videos,
            cache,
            rebuild,
            limit,
            presets,
            k,
            gap,
            seed_floor,
            act_floor,
            act_ramp,
            no_gate,
            out,
            per_query,
            window,
            stride,
            frames_per_window,
            no_speech,
            infer_url,
        } => run_eval(EvalArgs {
            manifest,
            videos,
            cache,
            rebuild,
            limit,
            presets,
            k,
            gap,
            seed_floor,
            gate: make_gate(act_floor, act_ramp, no_gate),
            out,
            per_query,
            params: ChunkParams {
                window,
                stride,
                frames_per_window,
            },
            no_speech,
            infer_url,
        }),
        Command::Serve { addr } => service::serve(&addr),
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
    service::ensure(&client, infer_url)?;

    let params = ChunkParams {
        window,
        stride,
        frames_per_window,
    };
    let index = build_and_save(&input, &out, params, no_speech, &client, &|m| println!("  {m}"))?;
    println!(
        "built index: {} windows, {} transcript segments → {}",
        index.windows.len(),
        index.speech_segments.len(),
        out.display()
    );
    Ok(())
}

/// Build an index from `input` and persist it to `out`, returning it. Intermediate
/// ffmpeg artifacts go in a temp workdir that's cleaned up afterward.
fn build_and_save(
    input: &Path,
    out: &Path,
    params: ChunkParams,
    no_speech: bool,
    client: &InferClient,
    progress: &dyn Fn(&str),
) -> Result<VideoIndex> {
    let workdir = make_workdir("build")?;
    let result = build_index(input, params, client, no_speech, &workdir, progress);
    let _ = std::fs::remove_dir_all(&workdir); // best-effort cleanup
    let index = result?;
    index.save(out)?;
    Ok(index)
}

#[allow(clippy::too_many_arguments)]
fn run_search(
    index_dir: PathBuf,
    query: String,
    k: usize,
    [wv, wa, wt]: [f64; 3],
    gap: Option<f64>,
    gate: ActivationGate,
    infer_url: &str,
) -> Result<()> {
    let client = InferClient::new(infer_url);
    let health = service::ensure(&client, infer_url)?;
    let weights = Weights {
        video: wv,
        audio: wa,
        speech: wt,
    };

    // A `.vindex` dir has an index.json; anything else is treated as a corpus
    // root — a directory of `<name>.vindex/` indices searched together.
    if index_dir.join("index.json").exists() {
        run_search_single(&client, &health, &index_dir, &query, k, weights, gap, gate)
    } else {
        run_search_corpus(&client, &health, &index_dir, &query, k, weights, gap, gate)
    }
}

/// Search a single index directory.
#[allow(clippy::too_many_arguments)]
fn run_search_single(
    client: &InferClient,
    health: &Health,
    index_dir: &Path,
    query: &str,
    k: usize,
    weights: Weights,
    gap: Option<f64>,
    gate: ActivationGate,
) -> Result<()> {
    let index = VideoIndex::load(index_dir)
        .with_context(|| format!("loading index {}", index_dir.display()))?;
    verify_models(&index.meta.models, health)?;

    let params = SearchParams {
        k,
        weights,
        gap: gap.unwrap_or(index.meta.stride),
        seed_floor: 0.0,
        gate,
    };
    let hits = search(&index, client, query, &params)?;
    if hits.is_empty() {
        println!("no matches");
        return Ok(());
    }
    for (rank, hit) in hits.iter().enumerate() {
        print_hit(rank, hit, None);
    }
    Ok(())
}

/// Search every `<name>.vindex/` index under `root`, ranking moments across all
/// of them (e.g. finding a scene anywhere in a series).
#[allow(clippy::too_many_arguments)]
fn run_search_corpus(
    client: &InferClient,
    health: &Health,
    root: &Path,
    query: &str,
    k: usize,
    weights: Weights,
    gap: Option<f64>,
    gate: ActivationGate,
) -> Result<()> {
    let entries = discover_corpus(root)?;
    if entries.is_empty() {
        bail!(
            "no indices found under {} (expected one or more <name>.vindex/ directories, \
             or point at a single .vindex directory)",
            root.display()
        );
    }
    let loaded: Vec<(String, VideoIndex)> = entries
        .into_iter()
        .map(|(label, path)| {
            VideoIndex::load(&path)
                .with_context(|| format!("loading index {}", path.display()))
                .map(|ix| (label, ix))
        })
        .collect::<Result<_>>()?;
    for (label, ix) in &loaded {
        verify_models(&ix.meta.models, health).with_context(|| format!("index {label:?}"))?;
    }
    println!("searching {} videos under {}", loaded.len(), root.display());

    let params = SearchParams {
        k,
        weights,
        // Series episodes share build params, so any index's stride is the gap default.
        gap: gap.unwrap_or(loaded[0].1.meta.stride),
        seed_floor: 0.0,
        gate,
    };
    let corpus: Vec<CorpusIndex> = loaded
        .iter()
        .map(|(label, ix)| CorpusIndex {
            label: label.clone(),
            index: ix,
        })
        .collect();
    let hits = search_corpus(&corpus, client, query, &params)?;
    if hits.is_empty() {
        println!("no matches");
        return Ok(());
    }
    for (rank, ch) in hits.iter().enumerate() {
        print_hit(rank, &ch.hit, Some(&ch.video));
    }
    Ok(())
}

/// Print one ranked hit, optionally prefixed with its source video label.
fn print_hit(rank: usize, hit: &vindex_core::types::SearchHit, video: Option<&str>) {
    let loc = video.map(|v| format!("{v}  ")).unwrap_or_default();
    println!(
        "{}. {}{}–{}  (seek {})  score={:.2}",
        rank + 1,
        loc,
        format_timestamp(hit.span.start),
        format_timestamp(hit.span.end),
        format_timestamp(hit.peak),
        hit.score,
    );
    let attr: Vec<String> = hit
        .attribution
        .iter()
        .map(|c| {
            if c.weight < 1e-6 {
                format!("{:?} gated", c.channel)
            } else {
                format!("{:?} {:+.1}z ×{:.2}", c.channel, c.z, c.weight)
            }
        })
        .collect();
    println!("     matched: {}", attr.join(", "));
    if let Some(snippet) = &hit.snippet {
        println!("     speech: \"{snippet}\"");
    }
}

/// Discover `<name>.vindex/` index directories directly under `root`, returning
/// `(label, path)` sorted by label. The label is the directory name with a
/// trailing `.vindex` stripped (e.g. `S01E04.vindex` → `S01E04`).
fn discover_corpus(root: &Path) -> Result<Vec<(String, PathBuf)>> {
    let rd = std::fs::read_dir(root)
        .with_context(|| format!("reading corpus dir {}", root.display()))?;
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    for entry in rd {
        let path = entry.context("reading corpus entry")?.path();
        if !path.join("index.json").exists() {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("video");
        let label = name.strip_suffix(".vindex").unwrap_or(name).to_string();
        out.push((label, path));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// Bundled arguments for [`run_eval`] (keeps the `main` match arm readable).
struct EvalArgs {
    manifest: PathBuf,
    videos: PathBuf,
    cache: Option<PathBuf>,
    rebuild: bool,
    limit: Option<usize>,
    presets: Vec<String>,
    k: usize,
    gap: Option<f64>,
    seed_floor: f64,
    gate: ActivationGate,
    out: Option<PathBuf>,
    per_query: Option<PathBuf>,
    params: ChunkParams,
    no_speech: bool,
    infer_url: String,
}

/// One query in a benchmark manifest (JSONL, one object per line).
#[derive(serde::Deserialize)]
struct EvalItem {
    #[serde(default)]
    id: Option<String>,
    /// Video path, resolved against `--videos` if relative.
    video: String,
    query: String,
    /// Ground-truth moment spans `[[start, end], ...]` in seconds (usually one).
    spans: Vec<[f64; 2]>,
    #[serde(default)]
    #[allow(dead_code)]
    duration: Option<f64>,
}

/// Evaluate retrieval quality, sweeping fusion-weight presets over a benchmark.
fn run_eval(a: EvalArgs) -> Result<()> {
    let presets = parse_presets(&a.presets)?;
    let items = read_manifest(&a.manifest, a.limit)?;
    if items.is_empty() {
        bail!("manifest {} has no entries", a.manifest.display());
    }
    let cache_dir = a
        .cache
        .clone()
        .unwrap_or_else(|| a.manifest.with_extension("indices"));
    std::fs::create_dir_all(&cache_dir)
        .with_context(|| format!("creating cache dir {}", cache_dir.display()))?;

    let client = InferClient::new(&a.infer_url);
    let health = service::ensure(&client, &a.infer_url)?;

    let cfg = RecallConfig::default();
    let mut tallies: Vec<RecallTally> = presets.iter().map(|_| RecallTally::new(cfg.clone())).collect();
    // Per-query IoU records (only collected when --per-query is set).
    let mut per_query: Vec<PerQueryRecord> = Vec::new();

    // Group queries by video so each index is built/loaded exactly once.
    let groups = group_by_video(&items);
    let total_videos = groups.len();
    let mut videos_skipped = 0usize;

    for (vi, (video_rel, idxs)) in groups.iter().enumerate() {
        let video_path = resolve_video(&a.videos, video_rel);
        if !video_path.exists() {
            eprintln!(
                "[{}/{}] skip (missing video): {}",
                vi + 1,
                total_videos,
                video_path.display()
            );
            videos_skipped += 1;
            continue;
        }

        let cache_path = cache_dir.join(cache_name(&video_path, &a.params, a.no_speech));
        let index = match load_or_build(&cache_path, &video_path, &a, &client, vi + 1, total_videos)
        {
            Ok(ix) => ix,
            Err(e) => {
                eprintln!(
                    "[{}/{}] skip (build failed): {} — {e:#}",
                    vi + 1,
                    total_videos,
                    video_path.display()
                );
                videos_skipped += 1;
                continue;
            }
        };
        // A cached index built with different encoders than the running service
        // would score garbage — fail loudly rather than silently.
        verify_models(&index.meta.models, &health)
            .with_context(|| format!("cached index {}", video_path.display()))?;

        let gap = a.gap.unwrap_or(index.meta.stride);
        for &qi in idxs {
            let item = &items[qi];
            let gts: Vec<TimeSpan> = item.spans.iter().map(|s| TimeSpan::new(s[0], s[1])).collect();
            if gts.is_empty() {
                continue;
            }
            // Embed once per query; re-rank under each preset for ~free.
            let scored = score_query(&index, &client, &item.query)
                .with_context(|| format!("scoring query {:?}", item.query))?;
            let mut pq_presets: Vec<PerQueryPreset> = Vec::new();
            for (pi, (label, weights)) in presets.iter().enumerate() {
                let params = SearchParams {
                    k: a.k,
                    weights: *weights,
                    gap,
                    seed_floor: a.seed_floor,
                    gate: a.gate,
                };
                let preds: Vec<TimeSpan> =
                    rank(&index, &scored, &params).iter().map(|h| h.span).collect();
                tallies[pi].add(&preds, &gts);
                if a.per_query.is_some() {
                    pq_presets.push(PerQueryPreset {
                        label: label.clone(),
                        iou1: best_iou_at_n(&preds, &gts, 1),
                        iou5: best_iou_at_n(&preds, &gts, 5),
                    });
                }
            }
            if a.per_query.is_some() {
                // Per-channel confidence (mean top z) — for calibrating the gate.
                let conf = |s: &Option<Vec<f64>>| s.as_ref().map(|v| channel_confidence(&zscore(v)));
                per_query.push(PerQueryRecord {
                    id: item.id.clone().unwrap_or_default(),
                    query: item.query.clone(),
                    conf_video: conf(&scored.raw.video),
                    conf_audio: conf(&scored.raw.audio),
                    conf_speech: conf(&scored.raw.speech),
                    presets: pq_presets,
                });
            }
        }
    }

    if let Some(path) = &a.per_query {
        write_per_query(path, &per_query)?;
        println!("wrote {} per-query records to {}", per_query.len(), path.display());
    }

    report_eval(&a, &presets, &tallies, &cfg, total_videos, videos_skipped)
}

/// One query's top-1/top-5 IoU under each preset, for offline subset analysis.
#[derive(serde::Serialize)]
struct PerQueryRecord {
    id: String,
    query: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    conf_video: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    conf_audio: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    conf_speech: Option<f64>,
    presets: Vec<PerQueryPreset>,
}

#[derive(serde::Serialize)]
struct PerQueryPreset {
    label: String,
    iou1: f64,
    iou5: f64,
}

/// Write per-query IoU records as JSONL (one object per line).
fn write_per_query(path: &Path, records: &[PerQueryRecord]) -> Result<()> {
    use std::io::Write;
    let mut buf = String::new();
    for r in records {
        let line = serde_json::to_string(r).context("serializing per-query record")?;
        buf.push_str(&line);
        buf.push('\n');
    }
    let mut f = std::fs::File::create(path)
        .with_context(|| format!("creating {}", path.display()))?;
    f.write_all(buf.as_bytes())
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// Load a cached index, or build (and cache) it if missing / `--rebuild`.
fn load_or_build(
    cache_path: &Path,
    video_path: &Path,
    a: &EvalArgs,
    client: &InferClient,
    n: usize,
    total: usize,
) -> Result<VideoIndex> {
    let cached = cache_path.join("index.json").exists();
    if cached && !a.rebuild {
        println!("[{n}/{total}] cached {}", video_path.display());
        return VideoIndex::load(cache_path);
    }
    println!("[{n}/{total}] building {}", video_path.display());
    build_and_save(video_path, cache_path, a.params, a.no_speech, client, &|_| {})
}

/// Resolve a manifest `video` field against the `--videos` root (absolute paths
/// are used as-is).
fn resolve_video(root: &Path, rel: &str) -> PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        root.join(p)
    }
}

/// Group manifest entry indices by their `video` field, preserving first-seen order.
fn group_by_video(items: &[EvalItem]) -> Vec<(String, Vec<usize>)> {
    let mut order: Vec<String> = Vec::new();
    let mut groups: std::collections::HashMap<String, Vec<usize>> = std::collections::HashMap::new();
    for (i, item) in items.iter().enumerate() {
        groups
            .entry(item.video.clone())
            .or_insert_with(|| {
                order.push(item.video.clone());
                Vec::new()
            })
            .push(i);
    }
    order
        .into_iter()
        .map(|v| {
            let idxs = groups.remove(&v).unwrap_or_default();
            (v, idxs)
        })
        .collect()
}

/// A stable, collision-resistant cache directory name keyed on the video path
/// and the build parameters (so different build settings don't clobber).
fn cache_name(video: &Path, params: &ChunkParams, no_speech: bool) -> String {
    let mut h = DefaultHasher::new();
    video.hash(&mut h);
    params.window.to_bits().hash(&mut h);
    params.stride.to_bits().hash(&mut h);
    params.frames_per_window.hash(&mut h);
    no_speech.hash(&mut h);
    let stem = video.file_stem().and_then(|s| s.to_str()).unwrap_or("video");
    let stem: String = stem
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .take(48)
        .collect();
    format!("{stem}-{:016x}.vindex", h.finish())
}

/// Read a JSONL manifest, optionally limited to the first `limit` entries.
fn read_manifest(path: &Path, limit: Option<usize>) -> Result<Vec<EvalItem>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading manifest {}", path.display()))?;
    let mut items = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let item: EvalItem = serde_json::from_str(line)
            .with_context(|| format!("parsing manifest line {}", lineno + 1))?;
        items.push(item);
        if let Some(lim) = limit {
            if items.len() >= lim {
                break;
            }
        }
    }
    Ok(items)
}

/// The default fusion ablation: each channel alone, video+audio, and all three.
fn default_presets() -> Vec<(String, Weights)> {
    let w = |video, audio, speech| Weights { video, audio, speech };
    vec![
        ("video".into(), w(1.0, 0.0, 0.0)),
        ("audio".into(), w(0.0, 1.0, 0.0)),
        ("speech".into(), w(0.0, 0.0, 1.0)),
        ("video+audio".into(), w(1.0, 1.0, 0.0)),
        ("all".into(), w(1.0, 1.0, 1.0)),
        ("default".into(), w(1.0, 0.3, 0.3)), // shipped weights (see DESIGN §10)
    ]
}

/// Parse `--preset` specs (`label=wv,wa,wt`), or fall back to [`default_presets`].
fn parse_presets(specs: &[String]) -> Result<Vec<(String, Weights)>> {
    if specs.is_empty() {
        return Ok(default_presets());
    }
    specs.iter().map(|s| parse_preset(s)).collect()
}

fn parse_preset(spec: &str) -> Result<(String, Weights)> {
    let (label, triple) = spec
        .split_once('=')
        .with_context(|| format!("preset {spec:?} must be 'label=wv,wa,wt'"))?;
    let parts: Vec<&str> = triple.split(',').collect();
    if parts.len() != 3 {
        bail!("preset {spec:?} weights must be three comma-separated numbers 'wv,wa,wt'");
    }
    let parse = |s: &str| -> Result<f64> {
        s.trim()
            .parse::<f64>()
            .with_context(|| format!("preset {spec:?}: {s:?} is not a number"))
    };
    Ok((
        label.trim().to_string(),
        Weights {
            video: parse(parts[0])?,
            audio: parse(parts[1])?,
            speech: parse(parts[2])?,
        },
    ))
}

/// Print the comparison table and (optionally) write the JSON report.
fn report_eval(
    a: &EvalArgs,
    presets: &[(String, Weights)],
    tallies: &[RecallTally],
    cfg: &RecallConfig,
    total_videos: usize,
    videos_skipped: usize,
) -> Result<()> {
    let scored = tallies.first().map(|t| t.n_queries()).unwrap_or(0);
    println!();
    println!(
        "scored {scored} queries over {} videos ({videos_skipped} skipped); window {}s/stride {}s, frames/window {}{}",
        total_videos - videos_skipped,
        a.params.window,
        a.params.stride,
        a.params.frames_per_window,
        if a.no_speech { ", no-speech" } else { "" },
    );

    // Column headers from the recall config (e.g. "R1@.5").
    let mut header = format!("{:<14}", "preset");
    for &n in &cfg.ns {
        for &m in &cfg.thresholds {
            header.push_str(&format!("  {:>7}", format!("R{n}@{}", fmt_thresh(m))));
        }
    }
    header.push_str(&format!("  {:>7}", "mIoU"));
    println!("{header}");
    println!("{}", "-".repeat(header.len()));

    for ((label, _), tally) in presets.iter().zip(tallies) {
        let mut row = format!("{label:<14}");
        for (_, _, recall) in tally.cells() {
            row.push_str(&format!("  {:>7}", fmt_pct(recall)));
        }
        row.push_str(&format!("  {:>7.3}", tally.miou()));
        println!("{row}");
    }

    if let Some(out) = &a.out {
        let report = build_report(a, presets, tallies, cfg, total_videos, videos_skipped, scored);
        let json = serde_json::to_vec_pretty(&report).context("serializing eval report")?;
        std::fs::write(out, json).with_context(|| format!("writing {}", out.display()))?;
        println!("\nwrote {}", out.display());
    }
    Ok(())
}

fn fmt_thresh(m: f64) -> String {
    // ".5" style (drop the leading zero) to keep columns narrow.
    format!("{m:.1}").trim_start_matches('0').to_string()
}

fn fmt_pct(x: f64) -> String {
    format!("{:.1}", x * 100.0)
}

// ---- JSON report types ----

#[derive(serde::Serialize)]
struct EvalReport {
    manifest: String,
    queries_scored: u64,
    videos: usize,
    videos_skipped: usize,
    window: f64,
    stride: f64,
    frames_per_window: usize,
    no_speech: bool,
    recall_ns: Vec<usize>,
    iou_thresholds: Vec<f64>,
    presets: Vec<PresetReport>,
}

#[derive(serde::Serialize)]
struct PresetReport {
    label: String,
    weights: [f64; 3],
    miou: f64,
    cells: Vec<CellReport>,
}

#[derive(serde::Serialize)]
struct CellReport {
    n: usize,
    iou: f64,
    recall: f64,
}

#[allow(clippy::too_many_arguments)]
fn build_report(
    a: &EvalArgs,
    presets: &[(String, Weights)],
    tallies: &[RecallTally],
    cfg: &RecallConfig,
    total_videos: usize,
    videos_skipped: usize,
    scored: u64,
) -> EvalReport {
    let preset_reports = presets
        .iter()
        .zip(tallies)
        .map(|((label, w), tally)| PresetReport {
            label: label.clone(),
            weights: [w.video, w.audio, w.speech],
            miou: tally.miou(),
            cells: tally
                .cells()
                .map(|(n, iou, recall)| CellReport { n, iou, recall })
                .collect(),
        })
        .collect();
    EvalReport {
        manifest: a.manifest.display().to_string(),
        queries_scored: scored,
        videos: total_videos - videos_skipped,
        videos_skipped,
        window: a.params.window,
        stride: a.params.stride,
        frames_per_window: a.params.frames_per_window,
        no_speech: a.no_speech,
        recall_ns: cfg.ns.clone(),
        iou_thresholds: cfg.thresholds.clone(),
        presets: preset_reports,
    }
}

/// Build an [`ActivationGate`] from CLI flags (`--no-gate` wins over floor/ramp).
fn make_gate(floor: f64, ramp: f64, no_gate: bool) -> ActivationGate {
    if no_gate {
        ActivationGate::disabled()
    } else {
        ActivationGate { floor, ramp }
    }
}

/// Reject an index whose query encoders differ from the running service — the
/// per-channel cosine would compare vectors from two different models and score
/// garbage. Only the query-time encoders matter (video/audio/speech); Whisper
/// is a build-time-only model whose output is already baked into the transcript
/// vectors, so a Whisper difference is harmless at search time. An older service
/// that doesn't report its models can't be checked, so we skip rather than block.
fn verify_models(index: &ModelIds, health: &Health) -> Result<()> {
    let Some(svc) = &health.models else {
        return Ok(());
    };
    let bad: Vec<String> = [
        ("video", &index.video, &svc.video),
        ("audio", &index.audio, &svc.audio),
        ("speech", &index.speech, &svc.speech),
    ]
    .into_iter()
    .filter(|(_, idx, svc)| idx != svc)
    .map(|(ch, idx, svc)| format!("  {ch}: index has {idx:?}, service has {svc:?}"))
    .collect();
    if !bad.is_empty() {
        bail!(
            "index was built with different models than the running service:\n{}\n\
             rebuild the index, or run the service with the models it was built with",
            bad.join("\n")
        );
    }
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
