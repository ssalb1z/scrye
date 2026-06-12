# scrye

**Semantic search along a video timeline.** Index a video file once, then ask
for a moment in plain language — *"batman jumps off a roof"*, *"an explosion"*,
*"the part where they say 'I am your father'"* — and get back the timestamps to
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

# Start the inference service (loads the models)
cd infer
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install sentencepiece    # SigLIP tokenizer
.venv/bin/python server.py                        # serves http://127.0.0.1:8000
```

Models download from the Hugging Face Hub on first use and are cached locally.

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

| Flag | Meaning |
|---|---|
| `-k` | number of result ranges (default 5) |
| `--wv` / `--wa` / `--wt` | video / audio / speech channel weights |
| `--gap` | max gap (s) for merging windows into one range |
