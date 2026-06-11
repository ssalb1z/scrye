# vindex inference service

The Python side of the hybrid architecture (see `../DESIGN.md` §7). Rust does
ffmpeg/orchestration/math; this FastAPI service does *only* model inference and
returns vectors over local HTTP.

## Models

| Channel | Model | Dim | Notes |
|---|---|---|---|
| Video (frames) + text | SigLIP (`google/siglip-base-patch16-224`) | 768 | frames mean-pooled per window |
| Audio events + text | CLAP (`laion/clap-htsat-unfused`) | 512 | wav resampled to 48 kHz mono |
| Speech transcript text | bge (`BAAI/bge-small-en-v1.5`) | 384 | English-only |
| Transcription | faster-whisper `small` | — | CPU/int8 (CTranslate2, no MPS) |

The three search channels live in **different** embedding spaces; fusion is
score-level and per-channel z-normalized on the Rust side, so a query is
embedded once per channel (`siglip_text`, `clap_text`, `bge`).

> We originally specced LanguageBind for a unified video+audio space, but it
> doesn't install on Apple Silicon (no PyPI package; needs transformers 4.30 +
> `decord` + `pytorchvideo`). SigLIP+CLAP install cleanly on the modern stack.

## Setup

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install sentencepiece   # SigLIP tokenizer
```

Models download from the HF Hub on first use (~1.5 GB total) and are cached.

## Run

```sh
.venv/bin/python server.py --host 127.0.0.1 --port 8000
```

Models lazy-load on first request, so the server is up immediately; `/health`
reports which are loaded.

## Endpoints

```
GET  /health         -> {ok, models_loaded, detail:{siglip,clap,bge,whisper}}
POST /embed/text     {texts:[..], encoder:"siglip_text"|"clap_text"|"bge"} -> {vecs:[[f32]]}
POST /embed/video    {frame_paths:[..], window:{start,end}}                -> {vec:[f32]}
POST /embed/audio    {wav_path}                                            -> {vec:[f32]}
POST /transcribe     {wav_path}  (VAD + word timestamps)                   -> {segments:[..]}
```

All vectors are L2-normalized. Paths are read from the local filesystem (Rust
writes ffmpeg output to temp files and passes the paths).
