# Benchmark datasets

Where to get annotations + videos for each benchmark, and the `prepare.py`
invocation to turn them into a manifest. scrye needs the **raw video files**
(it runs ffmpeg + embeds), not the pre-extracted features most leaderboards
distribute — so video availability, not annotations, is usually the gating
factor.

Ranked roughly by how easy they are to actually run locally.

---

## 1. Charades-STA — easiest, recommended first

- **Videos:** the Charades dataset (`Charades_v1_480`, ~13 GB of `.mp4`) from
  the Allen Institute — <https://prior.allenai.org/projects/charades>. ~9.8k
  indoor-activity clips, ~30s each.
- **Annotations:** `charades_sta_train.txt` / `charades_sta_test.txt` — the STA
  split released with the "TALL" paper (Gao et al., ICCV 2017). Mirrored widely;
  search "charades_sta_test.txt". Optional `Charades_v1_test.csv` (ships with
  the dataset) gives per-clip durations.

```sh
python eval/prepare.py charades \
  --annotations charades_sta_test.txt \
  --csv Charades_v1_test.csv \
  --out charades_test.jsonl
vindex eval charades_test.jsonl --videos /path/to/Charades_v1_480 --window 2 --stride 1
```

These are home-recorded clips, so they **do** carry natural diegetic audio
(doors, running water, footsteps, the odd word) — they are *not* silent. What's
sparse is spoken **dialogue**, so `--no-speech` is a reasonable speed win
(it drops only the transcript channel, not the audio-event channel).

Empirically (154-video subset, `--window 2 --stride 1 --no-speech`): the
**video** channel carries Charades (R1@0.5 ≈ 42, mIoU ≈ 0.41). Adding the
audio-event channel at a *light* weight gives a small recall lift —
`--preset 'v+0.2a=1,0.2,0'` edged pure video on R1@0.5 and R5@0.5 — whereas
equal-weight fusion (`1,1,0`) slightly *hurt* tight-IoU precision. Note: a
per-query breakdown did **not** show that lift concentrating on
sound-producing actions, so treat the audio benefit as small and
mechanistically unconfirmed pending a full-set run. See eval/README.md.

---

## 2. QVHighlights — videos available, but it's a different metric

- **Videos + annotations:** the Moment-DETR repo
  <https://github.com/jayleicn/moment_detr> (`data/`). Use
  `highlight_val_release.jsonl` (the test split has no public windows).
- Videos are YouTube vlog/news clips, pre-trimmed to ~150s.

```sh
python eval/prepare.py qvhighlights \
  --annotations highlight_val_release.jsonl \
  --out qvh_val.jsonl
vindex eval qvh_val.jsonl --videos /path/to/qvh_videos
```

⚠️ QVHighlights' official metric is mAP over multiple relevant windows; our
harness reports a best-IoU-over-any-window recall proxy. Good for comparing
presets, not for leaderboard numbers.

---

## 3. ActivityNet-Captions — annotations easy, videos are the catch

- **Annotations:** <https://cs.stanford.edu/people/ranjaykrishna/densevid/>
  (`train.json`, `val_1.json`, `val_2.json`). One sentence ↔ one timestamp.
- **Videos:** YouTube-sourced — you must download them yourself (e.g. via the
  ActivityNet crawler), and a meaningful fraction of links are dead, so coverage
  is partial. `vindex eval` skips any manifest entry whose video file is
  missing and reports the skip count.

```sh
python eval/prepare.py activitynet --annotations val_1.json --out anet_val1.jsonl
vindex eval anet_val1.jsonl --videos /path/to/activitynet_videos
```

---

## 4. TACoS — experimental

- Cooking videos (MPII Composites). Annotations in the 2D-TAN release
  <https://github.com/microsoft/2D-TAN> (`data/TACoS/*.json`), with timestamps
  in **frames** — `prepare.py` converts via the json's `fps` (or `--fps`).

```sh
python eval/prepare.py tacos --annotations test.json --out tacos_test.jsonl
vindex eval tacos_test.jsonl --videos /path/to/tacos_videos --ext .avi
```

Verify the frame→second conversion against a couple of known clips before
trusting the numbers.

---

## 5. DiDeMo — experimental

- Annotations <https://github.com/LisaAnne/LocalizingMoments> (`*_data.json`);
  Flickr videos. Times are 5-second-chunk indices; `prepare.py` converts to
  seconds and emits each annotator's segment as a separate gt span.

```sh
python eval/prepare.py didemo --annotations val_data.json --out didemo_val.jsonl
vindex eval didemo_val.jsonl --videos /path/to/didemo_videos
```

⚠️ DiDeMo's official metric uses a consensus segment and a fixed IoU set; our
output is a proxy.

---

## Bring your own

You don't need a public benchmark — hand-write a manifest for your own footage:

```json
{"video": "lecture.mp4", "query": "the speaker draws a diagram", "spans": [[612, 640]]}
```

One JSON object per line, `spans` in seconds, `video` relative to `--videos`.
