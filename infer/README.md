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

Usually you don't run this directly — `vindex` auto-spawns it (or `vindex serve`
runs it in the foreground). Models lazy-load on first request, so the server is
up immediately; `/health` reports which are loaded and the checkpoint ids.

## Endpoints

Every `/embed/*` response is a **packed matrix**: `{shape:[N,D], dtype:"f32",
data:"<base64 little-endian f32>"}` — cheaper to ship/parse than JSON arrays.
Video and audio are batched (one request embeds many windows in a single forward
pass).

```
GET  /health         -> {ok, models_loaded, detail:{...}, models:{video,audio,speech,whisper}}
POST /embed/text     {texts:[..], encoder:"siglip_text"|"clap_text"|"bge"} -> packed [N,D]
POST /embed/video    {items:[{frame_paths:[..], window:{start,end}}, ..]}  -> packed [N,D]
POST /embed/audio    {wav_paths:[..]}                                      -> packed [N,D]
POST /transcribe     {wav_path}  (VAD + word timestamps)                   -> {segments:[..]}
```

All vectors are L2-normalized. Paths are read from the local filesystem (Rust
writes ffmpeg output to temp files and passes the paths).
