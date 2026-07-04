# scrye

**Semantic search along a video timeline.**
aka Video Moment Retrieval (VMR) or Temporal Sentence Grounding In Videos (TSGV).
Index a video file once, then ask for a moment in plain language such as
*"batman jumps off a roof"*, *"an explosion"*,
*"the part where they say 'I am your father'"* and get back the timestamps to
seek to.

`scrye` indexes three independent channels and fuses them at query time:

| Channel | Captures | Encoder |
|---|---|---|
| **Video** | visual content (per-frame) | SigLIP |
| **Audio** | non-speech sound events | CLAP |
| **Speech** | spoken dialogue / narration | Whisper → bge |

It's a hybrid **Rust + Python** tool: Rust owns the CLI, ffmpeg orchestration,
index format, and fusion/search math; a thin Python service does only model
inference. See [DESIGN.md](DESIGN.md) for the full architecture.

## Setup

You'll need `ffmpeg`/`ffprobe` on your `PATH`, a Rust toolchain, and Python 3.12.

```sh
# Build the CLI
cargo build --release        # binary at target/release/vindex

# One-time: create the inference venv (loads the models)
cd infer
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install sentencepiece    # SigLIP tokenizer
```

You don't need to start the service by hand: `vindex build`/`search`/`eval`
**auto-spawn** a detached inference service (logs → `$TMPDIR/vindex-infer.log`)
if one isn't already running, and reuse it across commands. To run it in the
foreground instead:

```sh
vindex serve                 # serves http://127.0.0.1:8000
```

Set `VINDEX_INFER_DIR` / `VINDEX_PYTHON` if the venv lives elsewhere, or
`VINDEX_NO_SPAWN=1` to require an already-running service. Models download from
the Hugging Face Hub on first use and are cached locally.

## Building an index

```sh
# Index a video into movie.vindex/
vindex build movie.mp4

# Tune windowing, or skip the speech channel
vindex build movie.mp4 --out movie.vindex --window 4 --stride 2
vindex build movie.mp4 --no-speech
```

## Searching

```sh
vindex search movie.vindex "batman jumps off a roof"
```

```
1. 00:12:04–00:12:10  (seek 00:12:06)  score=3.41
     matched: Video +1.9z, Audio +0.7z
2. 00:48:22–00:48:30  (seek 00:48:25)  score=2.88
     matched: Speech +2.1z
     speech: "you can't be serious"
```

Each hit is a `[start, end]` range with a peak seek timestamp, the fused score,
which channels matched, and a transcript snippet when speech contributed.

```sh
# Return more results and re-weight the channels
vindex search movie.vindex "an explosion" -k 10 --wv 0.5 --wa 2.0 --wt 0.0
```

### Searching across a series

Point `search` at a directory of indices instead of a single one and it ranks
moments across all of them — e.g. finding a scene anywhere in a season:

```sh
# season/ contains S01E01.vindex/, S01E02.vindex/, …
vindex search season/ "the part where they open the safe" -k 5
```

```
searching 10 videos under season/
1. S01E07  00:22:14–00:22:31  (seek 00:22:20)  score=3.02
     matched: Video +2.6z ×1.00, Speech +1.1z ×0.30
     speech: "you really think the combination is her birthday?"
2. S01E03  00:08:41–00:08:49  (seek 00:08:45)  score=1.87
     matched: Video +1.7z ×1.00
```

Each hit is prefixed with the episode it came from. Channel scores are
z-normalized over the **whole series** (not per episode), so an episode where
the moment genuinely occurs outranks one where it doesn't — see
[DESIGN.md](DESIGN.md) §4.

| Flag | Meaning |
|---|---|
| `-k` | number of result ranges (default 5) |
| `--wv` / `--wa` / `--wt` | video / audio / speech channel weights |
| `--gap` | max gap (s) for merging windows into one range |

## Benchmarking

`vindex eval` scores retrieval quality against VMR benchmarks (Charades-STA,
QVHighlights, ActivityNet-Captions, …) and sweeps fusion-weight presets so you
can see whether multi-channel fusion beats any single channel:

```sh
python eval/prepare.py charades --annotations charades_sta_test.txt --out charades.jsonl
vindex eval charades.jsonl --videos /path/to/Charades_v1_480 --window 2 --stride 1
```

It builds/caches one index per video, then prints R@n,IoU=m + mIoU per preset.
See [eval/README.md](eval/README.md) and [eval/DATASETS.md](eval/DATASETS.md).
