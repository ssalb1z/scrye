# Benchmark evaluation

Measure scrye against public **video moment retrieval (VMR)** / temporal
grounding benchmarks, and — the interesting part — see whether multi-channel
fusion beats any single channel.

## How it works

1. **`prepare.py`** converts a benchmark's annotations into a normalized
   *manifest* (JSONL, one query per line):

   ```json
   {"id": "...", "video": "rel/path.mp4", "query": "...", "spans": [[start, end]], "duration": 30.1}
   ```

2. **`vindex eval`** consumes the manifest. It builds (and caches) one index per
   video, embeds each query once, then **re-ranks under several fusion-weight
   presets** and reports R@n,IoU=m + mIoU per preset. The query embedding is the
   expensive part and happens once, so adding presets is nearly free.

The manifest is the contract — any benchmark that can be coerced into it works,
and you can hand-write one for your own videos.

## Quick start (Charades-STA)

See [DATASETS.md](DATASETS.md) for downloads. Then:

```sh
# 1. Build a manifest from the official annotations.
python eval/prepare.py charades \
  --annotations charades_sta_test.txt \
  --csv Charades_v1_test.csv \
  --out charades_test.jsonl

# 2. Make sure the inference service is up (see ../infer/README.md).

# 3. Evaluate. Short clips → use a finer window grid than the feature-film default.
vindex eval charades_test.jsonl \
  --videos /path/to/Charades_v1_480 \
  --window 2 --stride 1 \
  --out charades_results.json
```

Output is a per-preset table:

```
scored 3720 queries over 1334 videos (0 skipped); window 2s/stride 1s, frames/window 4

preset            R1@.3   R1@.5   R1@.7   R5@.3   R5@.5   R5@.7     mIoU
----------------------------------------------------------------------------
video              ...
audio              ...
speech             ...
video+audio        ...
all                ...
```

The `video` vs `video+audio` vs `all` rows are the fusion ablation: if fusion
helps, the multi-channel rows beat the best single-channel row.

## Useful flags

| Flag | Purpose |
|---|---|
| `--limit N` | only the first N queries — smoke-test wiring before a full run |
| `--preset 'label=wv,wa,wt'` | custom preset(s), repeatable; overrides the default ablation |
| `--window` / `--stride` / `--frames-per-window` | build params (also key the index cache) |
| `--no-speech` | skip transcription when building (much faster; drops the speech channel) |
| `--cache <dir>` | where indices are cached (default: `<manifest>.indices/`) |
| `--rebuild` | force a rebuild even if a cached index exists |
| `--gap` / `--seed-floor` / `-k` | range-construction + recall-depth knobs |
| `--act-floor` / `--act-ramp` | per-channel activation gate (default `1.0`/`0.5`); confidence below `floor` gates a channel out, ramping to full over `floor+ramp` |
| `--no-gate` | disable the activation gate (raw weighted fusion) — use for clean single-channel ablation |
| `--per-query <file>` | dump per-query top-1/top-5 IoU + per-channel confidence (JSONL) for subset analysis |

## Notes & honest caveats

- **Building is the bottleneck.** Indexing is per-window model inference (plus
  Whisper if speech is on), done serially through one inference service.
  Thousands of clips can take hours on first run; indices are cached and reused
  across presets and re-runs, so iterate with `--limit` first.
- **Zero-shot baseline.** scrye does no per-dataset training, so compare it to
  *training-free / zero-shot* VMR methods, not fine-tuned SOTA (2D-TAN,
  Moment-DETR, QD-DETR, TimeChat, …), which will be much higher.
- **Per-frame video (no motion).** Action-centric benchmarks (Charades) are a
  hard case for the SigLIP frame encoder — expect a drop at IoU=0.7.
- **Audio vs. speech are different channels — don't conflate them.** Even
  "acted" benchmarks like Charades are home-recorded and carry real diegetic
  *sound* (doors, water, footsteps); what they lack is dense *dialogue*. So
  `--no-speech` (drops only the transcript channel) is often the right call,
  while the audio-event channel still has signal to work with.
- **Equal-weight fusion is usually not optimal.** On the Charades subset, video
  was the strongest single channel; equal-weight `all`/`video+audio` matched it
  on coarse recall but *regressed* tight-IoU precision, while a light audio
  weight (`v+0.2a=1,0.2,0`) edged pure video on both R1@0.5 and R5@0.5. Sweep
  the audio/speech weights down rather than assuming `1,1,1`. The re-rank is
  free (cached scores), so a weight sweep costs seconds. This finding is now
  baked into the defaults: weights `1.0/0.3/0.3` + the activation gate, shown as
  the `default` row in the ablation. **The gate is on by default**, so for a
  *clean* single-channel comparison pass `--no-gate`.
- **A win in aggregate metrics isn't proof of mechanism.** Use `--per-query` to
  dump top-1/top-5 IoU per preset and check *which* queries a channel helps on
  before claiming it captures a modality (e.g. tag sound-producing vs. static
  actions and compare the uplift across the split).
- **Multi-gt benchmarks** (QVHighlights, DiDeMo): the harness scores best-IoU
  over *any* ground-truth span, which is a reasonable recall proxy but **not**
  the official metric (QVHighlights uses mAP; DiDeMo uses a consensus segment).
  Use these for relative preset comparison, not leaderboard numbers.
