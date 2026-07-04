# Video Indexer — Design

A command-line tool that indexes a video file (e.g. `.mp4`) into time-sliced
chunks and enables **semantic search along the timeline**. Given a natural
query like *"find the bit where batman jumps off a roof"* it returns the
timestamp(s) of the matching moments so the user can skip straight there.

Status: **working end-to-end + tuned on real benchmarks (step 4 underway)** —
`vindex build` produces an index and `vindex search` returns ranked `[start,end]`
ranges with per-channel attribution and transcript snippets. Validated and tuned
against **Charades-STA** and **QVHighlights** via `vindex eval` (R@n,IoU=m +
mIoU). Findings drove the defaults: video is the workhorse, equal-weight fusion
underperforms it, so defaults are now down-weighted (`1.0/0.3/0.3`) plus a
per-channel **activation gate** that suppresses noise channels per query (§4,
§10). 23 Rust tests pass.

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
- **Per-channel activation gate (implemented).** z-scoring forces every channel
  to mean 0 / std 1, so a channel with *no* relevant content still produces a
  top window at +2σ. Fused at full weight that noise competes with real signal —
  which is exactly why equal-weight `all` fusion underperformed the best single
  channel in the evals. The gate scales each channel's weight by its per-query
  *confidence* (mean of its top z-scores, a sustained hotspot): the multiplier
  ramps 0→1 between `floor` and `floor+ramp`. Calibration finding: the channels'
  confidence distributions overlap (video ≈ audio ≈ 1.9; speech ≈ 1.25 is the
  separable one), so a conservative `floor` (~1.0) mainly suppresses dead speech
  and rescues naive weights; floors ≥1.4 start gating real video. The gate is
  robustness, not peak performance — the dominant lever is the base weights.

**Range construction.**
1. Seed: take the top fused-score windows (and/or those above a z-threshold).
2. Merge windows that overlap or sit within `--gap` (default = `stride`) into
   contiguous ranges.
3. Per range: `start = min`, `end = max` of member windows; range score =
   **max** member fused score; **peak timestamp** = center of the
   highest-scoring member window (a concrete seek point within the range).
4. Return top-`k` ranges by score, with channel attribution = each channel's
   contribution at the peak window (e.g. `video +1.8z, audio +0.6z`).

### Cross-video search (a series)

`vindex search` also accepts a *directory of indices* (`season/*.vindex/`) and
ranks moments across all of them — "find the scene, wherever in the series it
is." The only change from single-video search is the **z-scoring scope**: each
channel is normalized over **all windows of all videos pooled**, not per video.
This is what makes scores comparable across episodes. Per-video z is scale/shift
invariant to each video's own background, so it would put *every* episode's top
window at ~the same +2σ regardless of whether the query is actually relevant to
it — an irrelevant episode would surface a spurious hit at a competitive score.
Pooling makes a truly relevant moment stand out globally while irrelevant
episodes stay near 0. Ranges are still merged *within* each video (windows can't
cross a video boundary), then ranked globally and truncated to `k`; the query is
embedded once and scored against every index. Caveat: the activation gate is
weaker here — its confidence statistic (top-few pooled z) grows with the pool
size, so the down-weighted base weights (`1.0/0.3/0.3`) do most of the work.
Brute-force over every window is fine for a series (tens of episodes); a
library-scale corpus would want an ANN index.

---

## 5. CLI surface

```
vindex build  movie.mp4 [--out movie.vindex/] [--window 2] [--stride 1] [--no-speech]
vindex search movie.vindex/ "batman jumps off a roof" [-k 5] [--wv 1] [--wa 0.3] [--wt 0.3]
              [--act-floor 1.0] [--act-ramp 0.5] [--no-gate]
vindex search season/ "..."               # a dir of *.vindex/ → moments ranked across the series
vindex eval   manifest.jsonl --videos DIR [--preset 'label=wv,wa,wt'] [--window 2] [--stride 1]
              [--act-floor 1.0] [--act-ramp 0.5] [--no-gate] [--per-query out.jsonl]
vindex serve  [--addr 127.0.0.1:8000]     # run the inference service in the foreground
```

`build`/`search`/`eval` auto-spawn a detached inference service if one isn't
already answering `--infer-url` (opt out with `VINDEX_NO_SPAWN`); `serve` runs it
in the foreground. The venv is located via `VINDEX_INFER_DIR` (default `infer/`)
and `VINDEX_PYTHON`.

`eval` scores retrieval against VMR/temporal-grounding benchmarks (Charades-STA,
QVHighlights, ActivityNet-Captions, …), building/caching one index per video and
sweeping fusion-weight presets to quantify whether multi-channel fusion helps
(R@n,IoU=m + mIoU). See `eval/`. The search path is split into `score_query`
(per-channel embed+score, once per query) and `rank` (pure fusion+merge math),
so a preset sweep re-ranks cached scores without re-embedding.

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
them and returns vectors. JSON for control; every `/embed/*` response returns a
**packed** matrix (base64 little-endian f32 + `shape`) rather than JSON float
arrays — a long build embeds thousands of 512/768-d vectors, and packing is
~3-4× smaller and far cheaper to parse. Video and audio are **batched** (one
request per group of windows, `EMBED_BATCH=16`) so the per-call inference
overhead is amortized across a single forward pass. `/health` reports the loaded
checkpoint ids so the CLI can reject an index built with different encoders.

```
POST /embed/video   {items:[{frame_paths, window}, ...]}     -> {shape:[N,D], data:<b64 f32>}
POST /embed/audio   {wav_paths:[..]}                          -> {shape:[N,D], data:<b64 f32>}
POST /embed/text    {texts:[..], encoder:"siglip_text"|"clap_text"|"bge"} -> {shape:[N,D], data:<b64 f32>}
POST /transcribe    {wav_path}                               -> {segments:[{start,end,text,words}]}
GET  /health                                                 -> {ok, models_loaded, models:{video,audio,speech,whisper}}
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
- ✅ **Default fusion weights down-weighted to `1.0/0.3/0.3`** (not equal) — equal
  weights let audio/speech z-score noise beat the video signal (validated on
  Charades-STA + QVHighlights). Audio/speech are a light vote, not co-equal.
- ✅ **Per-channel activation gate** scales each channel's weight by its per-query
  confidence (mean top z-scores), ramping 0→1 over `[floor, floor+ramp]` (default
  `1.0`/`0.5`). Suppresses a channel that's pure noise for a query (esp. speech on
  non-speech queries) and keeps naive weights from cratering; `--no-gate` disables.
- ✅ Empty/silent audio windows (or windows past the end of the audio track) are
  padded with silence before CLAP — its feature extractor divides by waveform
  length and crashes on empty input.
- ✅ **Cross-video (series) search**: `search` on a directory of `*.vindex/`
  ranks moments across all of them, z-scoring each channel over the **pooled**
  corpus (not per video) so scores compare across episodes; ranges merge within
  a video, then rank globally. Query embedded once. Brute-force (fine for a
  series; ANN later for library scale). Mode chosen: moment retrieval across the
  corpus (not whole-episode document retrieval).
- ✅ **Batched + packed inference wire protocol**: `/embed/{video,audio,text}`
  return base64 little-endian f32 matrices (not JSON arrays); video/audio embed
  a batch of windows per request (`EMBED_BATCH=16`). Big build-time win.
- ✅ **Service lifecycle**: `vindex serve` runs the service in the foreground;
  other commands auto-spawn a detached instance and poll `/health`
  (`VINDEX_INFER_DIR`/`VINDEX_PYTHON`/`VINDEX_NO_SPAWN`).
- ✅ **Model-id guard**: the index records the checkpoints `/health` reported at
  build time; `search`/`eval` reject an index whose video/audio/speech encoders
  differ from the running service.

## 10. Open questions (to iterate)

0. **Service lifecycle** — **done.** `vindex serve` runs the service in the
   foreground; every other command auto-spawns a *detached* instance (new
   process group, logs → `$TMPDIR/vindex-infer.log`) when none answers `/health`
   and polls readiness (45s timeout). `VINDEX_INFER_DIR` / `VINDEX_PYTHON` locate
   the venv (default `infer/.venv/bin/python`); `VINDEX_NO_SPAWN` opts out.
1. **Fusion tuning** (mechanism + values now settled by eval). Defaults are
   `w_v/w_a/w_t = 1.0/0.3/0.3` (down-weighted audio/speech) plus the activation
   gate at `floor=1.0, ramp=0.5`. *Evidence (Charades-STA + QVHighlights):* video
   is the workhorse; equal-weight `all` (1,1,1) *underperforms* video alone, and a
   light audio/speech vote beats both. Shipped defaults score mIoU 0.520 on the
   QVH sample (top of the ablation) vs 0.424 for the old 1,1,1 default.
   - *Seed floor* turned out to be **required**, not optional — the overlapping
     window grid (stride < window) means consecutive windows always touch, so
     without a floor the merge step bridges every hotspot into one range.
     Implemented as `SearchParams.seed_floor` (default `0.0`).
   - *Per-channel activation floor* — **done** (`SearchParams.gate`, see §4). It's
     a robustness lever (rescues naive weights, suppresses dead channels), not a
     peak-performance one; base weights dominate.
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
7. **Cross-video search follow-ups** — (a) the corpus path is un-benchmarked;
   per-video R@n/mIoU doesn't measure "found the right episode" — needs a
   corpus-retrieval metric and a multi-video benchmark. (b) The gate is weak
   corpus-wide (confidence grows with pool size) — consider a pool-size-aware or
   per-video-then-aggregated confidence. (c) Brute-force NN over every window
   won't scale past a series; an ANN index (e.g. HNSW) is the library-scale
   path. (d) A `search --videos a.vindex,b.vindex` explicit-list form, and/or
   recursive discovery, if flat-directory discovery proves too rigid.
6. **Index versioning** — **done.** The index records the checkpoint ids the
   service actually reported at build time (`meta.models`, queried from
   `/health`), and `search`/`eval` reject an index whose video/audio/speech
   encoders differ from the running service (Whisper is build-time-only, so a
   Whisper difference is allowed). A stale on-disk layout is still caught by
   `INDEX_VERSION`.
```
