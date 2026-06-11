# Video Indexer — Design

A command-line tool that indexes a video file (e.g. `.mp4`) into time-sliced
chunks and enables **semantic search along the timeline**. Given a natural
query like *"find the bit where batman jumps off a roof"* it returns the
timestamp(s) of the matching moments so the user can skip straight there.

Status: **working end-to-end (step 3 done)** — `vindex build` produces an index
and `vindex search` returns ranked `[start,end]` ranges with per-channel
attribution and transcript snippets. Validated on a generated clip (colored
scenes + real speech): color queries land on the right scenes via the video
channel; spoken lines are retrieved via the speech channel; fusion weights are
tunable from the CLI. 16 Rust tests pass. Next: **step 4 — tuning** on real
footage (see §10).

**Implementation stack: hybrid Rust + Python.** Rust owns the application — CLI,
ffmpeg orchestration, windowing, index format, fusion/search math, and (later) a
web backend. A thin **Python inference service** owns *only* model inference
(PyTorch models with no viable Rust port). The two communicate over a local HTTP
boundary (see §7). That boundary is what let us swap the model backend
(LanguageBind → SigLIP+CLAP) without touching any Rust. The algorithmic design
below (channels, fusion, ranges) is language-agnostic.

---

## 1. Core principle

Everything we want to search over — video frames, audio segments, spoken
dialogue — is projected into a **text-queryable embedding space** by a
contrastive model (the query text lands in that same space). Search is then
nearest-neighbor lookup: embed the query, compute cosine similarity against the
indexed vectors, return the closest in time order.

Each channel uses a *different* such model (so three spaces, not one shared
space); they're combined at the **score** level, not by sharing a space — see
§4. No per-video training. The index is built once per video and reused.

---

## 2. Modalities & channels

A single query can be answered by different signals, so we index **three
independent channels** and fuse their scores at query time:

| Channel | Captures | Encoder | Example query it serves |
|---|---|---|---|
| **Video** | visual content (per-frame) | SigLIP image+text (768-d) | "batman jumps off a roof" |
| **Audio** | sound events / textures (non-speech) | CLAP audio+text (512-d) | "an explosion", "glass shattering" |
| **Speech** | spoken dialogue / narration (content) | Whisper → bge text (384-d) | "the part where they say 'I am your father'" |

Why three and not one:
- **Sound events vs. speech are different problems.** Audio-event embeddings
  capture *acoustic character* (a bang, a crowd roar) but are poor at the
  *words* being spoken. Dialogue search needs ASR (Whisper) + text embeddings.
- Keeping channels **separate** (rather than averaging into one vector per
  chunk) means a purely-visual or purely-auditory query isn't muddied by the
  other modality. We fuse at the **score** level with tunable weights.

---

## 3. Model choices

### Video: SigLIP (frames) + Audio: CLAP — validated on Apple Silicon
- **Video:** SigLIP (`google/siglip-base-patch16-224`, 768-d). ffmpeg samples
  frames per window; each frame is embedded and **mean-pooled** to a window
  vector. Image and text share SigLIP's space, so a text query matches frames.
- **Audio:** CLAP (`laion/clap-htsat-unfused`, 512-d). Purpose-built for
  sound-event ↔ text retrieval; wav resampled to 48 kHz mono. Audio and text
  share CLAP's space.
- Both install cleanly via modern `transformers` and run on **MPS**.
- **Trade-off (accepted):** SigLIP is per-frame, so no true *motion* modeling —
  "jumps" is matched as "a frame that looks mid-jump." This is the frame-based
  fallback we always had; the video/audio spaces are now *separate*, which is
  fine because fusion is score-level (§4).

> **Why not LanguageBind** (the original pick for a unified video+audio space +
> motion): it does not install on Apple Silicon — GitHub-only (no PyPI), needs
> `transformers==4.30` internals, `decord` (no arm64/py3.12 wheel → needs
> py3.11), and `pytorchvideo`. SigLIP+CLAP sidestep all of it. LanguageBind
> remains a future option behind the unchanged HTTP boundary (e.g. on Linux/CUDA
> or a py3.11 env).

### Speech: Whisper (`small`) + dedicated sentence embedder
- Whisper `small` (~500MB) for transcription — good accuracy/speed on Mac.
  - **VAD on** (Silero) — strips silence/music before transcription, cutting
    hallucinated phrases over non-speech regions.
  - **Word-level timestamps on** — Whisper's segment boundaries are coarse;
    word timestamps give tight range boundaries + a precise speech seek point.
  - Auto-detect language; transcribe in the original language.
- **Segment granularity:** embed each natural Whisper utterance, but **split any
  segment longer than ~10s** on word timestamps. Keeps transcript ranges tight
  (a long monologue otherwise stamps one uniform score across many windows).
- Transcript search is a text-to-text problem, so the **transcript channel uses
  a dedicated sentence embedder** rather than a CLIP-style text tower (which is
  trained on short captions and weak at sentence semantics).
  - **`bge-small-en`** (384-d) — English content + English queries.
    *Not* cross-lingual; swap to `bge-m3` (multilingual) if content may be
    non-English.
- Consequence: a text query is embedded **once per channel** — SigLIP-text
  (video), CLAP-text (audio), bge (speech). Each comparison happens in its own
  space; the resulting scores are z-normalized per-channel before fusion (§4),
  which is exactly why three separate spaces are fine.

---

## 4. Pipeline

### Indexing (`vindex build movie.mp4`)
1. **Probe** duration via ffprobe.
2. **Video + audio chunks** on a sliding window (default `W=4s`, `stride=2s`,
   both tunable):
   - ffmpeg extracts N frames for the window → SigLIP per-frame → **mean-pool**
     → `v_vec` (768-d)
   - ffmpeg extracts the audio slice (wav) → CLAP → `a_vec` (512-d)
   - *Frame sampling:* the video vector is a mean over the window's sampled
     frames, so it captures appearance but not motion; sampling density (frames
     per window) is a tunable knob.
3. **Speech channel** (once over the whole file, VAD + word timestamps on):
   - Whisper → transcript segments `[{start, end, text}]`; split segments >~10s
   - each (sub)segment text → `bge-small-en` → `t_vec` (384-d)
4. **Persist** (one directory per video, e.g. `movie.vindex/`):
   - `index.safetensors` — `V [N×768]`, `A [N×512]`, `T [M×384]`
   - `index.json`        — window + segment timestamps, transcript text,
     model ids/versions, window/stride
   - All vectors **L2-normalized** at index time (cosine = dot product).

### Query (`vindex search movie.vindex/ "<query>"`)
1. Embed query once per channel: SigLIP-text `q_v`, CLAP-text `q_a`, bge `q_t`.
2. Per-channel cosine over the canonical window grid (see below):
   `s_v = V·q_v`, `s_a = A·q_a`, `s_t = T·q_t` projected onto windows.
3. **Normalize + fuse** per window (see "Fusion & range construction").
4. **Merge** adjacent high-scoring windows into `[start, end]` ranges.
5. **Output:** ranked `[start, end]` ranges (`HH:MM:SS–HH:MM:SS`), fused score,
   a peak seek timestamp, **which channel(s) matched**, and the transcript
   snippet when speech contributed.

### Fusion & range construction

**Canonical timeline.** The video/audio sliding-window grid is the base
timeline (video and audio are extracted from the *same* windows, so already
aligned). Speech is on Whisper's irregular segment timeline; each window
inherits the score of the transcript segment(s) it overlaps (max over
overlaps). Result: one row per window with `(s_v, s_a, s_t)`.

**Normalization (this is what makes the weighted sum meaningful).** The three
encoders produce different cosine distributions (CLIP-style video/audio cosines
cluster low; sentence-embedder text cosines run higher/wider). A raw weighted
sum lets the widest-range channel dominate regardless of weights. So we
**z-score each channel per query** across all windows — `z = (s − μ) / σ` —
making each number "how far this window stands out from background, for this
channel." Then:

```
fused[w] = w_v·z_v[w] + w_a·z_a[w] + w_t·z_t[w]      # weights are CLI flags
```

- Query-adaptive: no offline calibration constants.
- Weights now meaningfully trade off channel importance.
- *Known noise source (defer):* a channel with no relevant content still yields
  mildly positive top z-scores. A per-channel activation floor fixes it later.

**Range construction.**
1. Seed: take the top fused-score windows (and/or those above a z-threshold).
2. Merge windows that overlap or sit within `--gap` (default = `stride`) into
   contiguous ranges.
3. Per range: `start = min`, `end = max` of member windows; range score =
   **max** member fused score; **peak timestamp** = center of the
   highest-scoring member window (a concrete seek point within the range).
4. Return top-`k` ranges by score, with channel attribution = each channel's
   contribution at the peak window (e.g. `video +1.8z, audio +0.6z`).

---

## 5. CLI surface

```
vindex build  movie.mp4 [--out movie.vindex/] [--window 2] [--stride 1] [--no-speech]
vindex search movie.vindex/ "batman jumps off a roof" [-k 5] [--wv 1] [--wa 1] [--wt 1]
```

## 6. Project layout (Cargo workspace + Python service)

```
video-indexer/
  Cargo.toml                 # workspace
  DESIGN.md
  crates/
    vindex-core/             # lib: types, index format (load/save), fusion,
                             #      search, range merge, infer-client. No CLI deps.
    vindex-cli/              # bin: clap subcommands; orchestrates ffmpeg + core
    # vindex-web/  (future)  # bin: axum HTTP API on top of vindex-core
  infer/                     # Python inference service (the model boundary)
    pyproject.toml
    server.py                # FastAPI: /health /embed/* /transcribe
```

Key Rust crates: `clap` (CLI), `serde`/`serde_json` (index sidecar + IPC),
`reqwest` (infer client), `ndarray` (fusion/search math), `safetensors`
(vector blobs — same format Python writes/reads), `anyhow`/`thiserror` (errors).
ffmpeg/ffprobe are invoked as **subprocesses** (`std::process::Command`), not via
libav bindings — simpler, and good Rust practice.

---

## 7. Architecture: the Rust ↔ Python boundary

**Why a service, not a one-shot subprocess.** Models are multi-GB and take
seconds to load. A persistent local HTTP service (FastAPI/uvicorn) loads them
**once** and serves both `build` (many embed calls) and `search` (a snappy
query without per-call model reload) — and the *same* service is reused verbatim
by the future web backend. The CLI can auto-spawn it and wait on `/health`, or
connect to an already-running instance.

**Division of labor — Rust does the systems work, Python only embeds.**

| Step | Owner |
|---|---|
| Probe duration, extract window frames + wav slices, full-audio wav | **Rust** (ffmpeg) |
| Embed frames → video vec; wav → audio vec; text → vec | Python (`/embed/*`) |
| Transcribe audio → segments + word timestamps | Python (`/transcribe`) |
| Split >10s segments, window grid, z-score fusion, range merge | **Rust** (`vindex-core`) |
| Index read/write, CLI, output formatting | **Rust** |

**Wire protocol (minimize data shuffled).** Rust writes ffmpeg output to temp
files and passes **file paths** to the service (same machine); the service reads
them and returns vectors. JSON for control; vectors returned packed (base64 f32
or a `safetensors` blob) rather than huge float arrays.

```
POST /embed/video   {frame_paths, window}                   -> {vec: [f32; D]}
POST /embed/audio   {wav_path}                               -> {vec: [f32; D]}
POST /embed/text    {texts:[..], encoder:"siglip_text"|"clap_text"|"bge"} -> {vecs:[[f32]]}
POST /transcribe    {wav_path}                               -> {segments:[{start,end,text,words}]}
GET  /health                                                 -> {ok, models_loaded}
```

**Index on disk** (`movie.vindex/`): one `index.safetensors` holding the
`video` / `audio` / `speech` matrices, plus `index.json` (window + segment
timestamps, transcript text, model ids/versions, window/stride). `safetensors`
is read/written natively by both Rust and Python.

---

## 8. Footprint & performance

- **Toolchains:** Rust (`cargo`) + a Python 3.12 env for `infer/` (validated).
- **First-run download ~4 GB:** ffmpeg (brew), torch/torchaudio/torchvision
  (~2.5 GB), SigLIP (~370 MB), CLAP (~600 MB), bge (~130 MB), Whisper `small`
  (~500 MB). Local thereafter.
- **SigLIP/CLAP/bge run on MPS; Whisper runs on CPU** (CTranslate2 has no MPS
  backend — fine at `small`). Indexing a long film is a one-time cost; the
  index is reused. Frame-sampling density trades build time for coverage.
- **IPC overhead is negligible** vs. inference — paths over localhost, vectors
  back as packed bytes.

---

## 9. Decisions log

- ✅ Text-queryable contrastive embeddings (text query → nearest neighbor).
- ✅ Backbone: **SigLIP (video frames) + CLAP (audio)** — *changed from
  LanguageBind*, which won't install on Apple Silicon (transformers 4.30 pin,
  `decord`/py3.11, `pytorchvideo`). Validated end-to-end on MPS. Trade-off:
  per-frame video (no motion). LanguageBind remains a future option behind the
  unchanged HTTP boundary.
- ✅ Three channels in *separate* spaces, fused at score level (z-norm makes
  heterogeneous spaces combine cleanly).
- ✅ Speech: Whisper `small`; transcript indexed with a dedicated sentence embedder.
- ✅ **Stack: hybrid Rust + Python.** Rust app (CLI/orchestration/math/web);
  thin Python FastAPI service does *only* model inference (LanguageBind has no
  Rust path). Communicate over local HTTP; Rust auto-spawns/health-checks it.
- ✅ Rust does ffmpeg (subprocess), windowing, fusion, ranges, index I/O.
- ✅ Index = single `index.safetensors` (video/audio/speech matrices) +
  `index.json` sidecar — `safetensors` is read/written by both Rust and Python.
- ✅ Channels kept separate (not averaged); fusion weights exposed as flags.
- ✅ Output = `[start, end]` ranges (+ a peak seek timestamp), not point stamps.
- ✅ Fusion = **per-query z-score per channel, then weighted sum** on a canonical
  video/audio window grid; speech projected onto windows by overlap.
- ✅ Ranges built by merging adjacent/overlapping seed windows (`--gap`, default
  = stride); range score = max member fused score.
- ✅ Default window/stride **4s/2s** (tunable); video encoder has a fixed-frame
  sampling ceiling that caps useful window length.
- ✅ Whisper **VAD on**, **word timestamps on**, auto-detect language.
- ✅ Speech indexed per natural utterance, **splitting segments >~10s**.
- ✅ Transcript embedder **`bge-small-en`** (English-only); swap to `bge-m3` for
  multilingual content.
- ✅ A channel with too little data (e.g. near-silent video) is dropped from
  fusion rather than z-scored into noise.
- ✅ Empty/silent audio windows (or windows past the end of the audio track) are
  padded with silence before CLAP — its feature extractor divides by waveform
  length and crashes on empty input.

## 10. Open questions (to iterate)

0. **Service lifecycle** — CLI auto-spawn vs. require a running `infer` service;
   how to point at the venv/python; readiness/timeout handling on `/health`.
1. **Fusion tuning** (mechanism settled; values open) — default weights `w_v/w_a/w_t`,
   and the `seed_floor` value. *Note:* a seed floor turned out to be **required**,
   not optional — the overlapping window grid (stride < window) means consecutive
   windows always touch, so without a floor the merge step bridges every hotspot
   into one range. Implemented as `SearchParams.seed_floor` (default `0.0`).
   Still open: a per-channel activation floor to suppress noise from channels
   with no relevant content.
2. **Range peak vs. score** — using max member score for ranking; revisit whether
   mean or a length-aware score ranks "moments" better. Pick `--gap` default.
   *Observed in the demo:* the peak window (highest fused score) isn't always the
   window where the *speech* matched, so the snippet/attribution can come from a
   video-dominant window while the speech-matching window sits elsewhere in the
   range. Consider choosing the peak per-channel, or surfacing the best speech
   window's snippet rather than the peak window's.
3. **Speech-on-grid projection** — confirm max-over-overlaps is right vs.
   length-weighted for split segments.
4. **MPS fallbacks / speed** — frame sampling count per window; whether to cap
   resolution; batch sizes for encoding.
5. **LanguageBind checkpoint variants** — which exact video/audio checkpoints
   (FT vs. merged) and their tradeoffs.
6. **Index versioning** — store model ids/versions in `meta.json` so a stale
   index built with a different model is detected and rejected.
```
