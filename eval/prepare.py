#!/usr/bin/env python3
"""Convert public video-moment-retrieval benchmarks into the normalized manifest
that `vindex eval` consumes.

Manifest = JSON Lines, one query per line:

    {"id": "...", "video": "rel/path.mp4", "query": "...",
     "spans": [[start, end], ...], "duration": 30.1}

`spans` are ground-truth moments in **seconds**; `video` is resolved against the
`--videos` root passed to `vindex eval` (so emit a path relative to your video
directory). `id` and `duration` are optional/informational.

Each subcommand reads a benchmark's official annotation file(s) and writes the
manifest to --out (or stdout). Only Python's standard library is used.

See DATASETS.md for where to download annotations and videos for each benchmark.
"""

import argparse
import json
import sys
from pathlib import Path


def emit(items, out):
    """Write an iterable of dict rows as JSONL to `out` (a path or None=stdout)."""
    fh = open(out, "w") if out else sys.stdout
    try:
        n = 0
        for it in items:
            fh.write(json.dumps(it) + "\n")
            n += 1
    finally:
        if out:
            fh.close()
    print(f"wrote {n} queries -> {out or 'stdout'}", file=sys.stderr)


# --- Charades-STA ----------------------------------------------------------
# charades_sta_{train,test}.txt lines: "<vid> <start> <end>##<sentence>"
# (start/end in seconds). Videos: Charades_v1_480/<vid>.mp4.
def prep_charades(args):
    durations = {}
    if args.csv:
        import csv

        with open(args.csv, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("id") and row.get("length"):
                    try:
                        durations[row["id"]] = float(row["length"])
                    except ValueError:
                        pass

    def rows():
        with open(args.annotations) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line or "##" not in line:
                    continue
                meta, sentence = line.split("##", 1)
                parts = meta.split()
                if len(parts) < 3:
                    continue
                vid, start, end = parts[0], float(parts[1]), float(parts[2])
                yield {
                    "id": f"{vid}#{i}",
                    "video": f"{vid}{args.ext}",
                    "query": sentence.strip(),
                    "spans": [[start, end]],
                    **({"duration": durations[vid]} if vid in durations else {}),
                }

    emit(rows(), args.out)


# --- QVHighlights ----------------------------------------------------------
# highlight_{train,val}_release.jsonl: one JSON object per line with
# `relevant_windows` (the gt moments, in seconds). test split has none (held out).
def prep_qvhighlights(args):
    def rows():
        with open(args.annotations) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                windows = o.get("relevant_windows")
                if not windows:
                    continue  # test split / no ground truth
                yield {
                    "id": str(o.get("qid", "")),
                    "video": f"{o['vid']}{args.ext}",
                    "query": o["query"],
                    "spans": [[float(a), float(b)] for a, b in windows],
                    **({"duration": float(o["duration"])} if "duration" in o else {}),
                }

    emit(rows(), args.out)


# --- ActivityNet-Captions --------------------------------------------------
# {train,val_1,val_2}.json: {"v_XXXX": {"duration", "timestamps":[[s,e]], "sentences":[..]}}
# One query per sentence. Videos are YouTube-sourced: v_XXXX.mp4.
def prep_activitynet(args):
    data = json.load(open(args.annotations))

    def rows():
        for vid, v in data.items():
            dur = v.get("duration")
            ts = v.get("timestamps", [])
            sents = v.get("sentences", [])
            for i, (span, sent) in enumerate(zip(ts, sents)):
                s, e = float(span[0]), float(span[1])
                if dur:  # clamp to the clip
                    s, e = max(0.0, min(s, dur)), max(0.0, min(e, dur))
                if e <= s:
                    continue
                yield {
                    "id": f"{vid}#{i}",
                    "video": f"{vid}{args.ext}",
                    "query": sent.strip(),
                    "spans": [[s, e]],
                    **({"duration": float(dur)} if dur else {}),
                }

    emit(rows(), args.out)


# --- TACoS (experimental) --------------------------------------------------
# 2D-TAN-style json: {"<name>": {"num_frames", "fps", "timestamps":[[startF,endF]],
# "sentences":[..]}}. timestamps are in FRAMES → convert with fps.
def prep_tacos(args):
    data = json.load(open(args.annotations))

    def rows():
        for name, v in data.items():
            fps = float(v.get("fps", args.fps))
            ts = v.get("timestamps", [])
            sents = v.get("sentences", [])
            stem = name[:-4] if name.lower().endswith((".avi", ".mp4")) else name
            dur = v.get("num_frames", 0) / fps if v.get("num_frames") else None
            for i, (span, sent) in enumerate(zip(ts, sents)):
                s, e = float(span[0]) / fps, float(span[1]) / fps
                if e <= s:
                    continue
                yield {
                    "id": f"{stem}#{i}",
                    "video": f"{stem}{args.ext}",
                    "query": sent.strip(),
                    "spans": [[s, e]],
                    **({"duration": dur} if dur else {}),
                }

    emit(rows(), args.out)


# --- DiDeMo (experimental) -------------------------------------------------
# {train,val,test}_data.json: list of {"video", "description", "times":[[startC,endC]]}
# where times are 5s-chunk indices (inclusive) → seconds = [c0*5, (c1+1)*5].
# Annotators disagree; we emit every annotation as a separate gt span (the
# `vindex eval` metric scores best-IoU over any gt). The official DiDeMo metric
# uses a consensus segment + a different IoU set, so treat these numbers as a proxy.
def prep_didemo(args):
    data = json.load(open(args.annotations))
    CHUNK = 5.0

    def rows():
        for i, o in enumerate(data):
            times = o.get("times", [])
            if not times:
                continue
            spans = []
            for c0, c1 in times:
                s, e = c0 * CHUNK, (c1 + 1) * CHUNK
                if [s, e] not in spans:
                    spans.append([s, e])
            yield {
                "id": str(o.get("annotation_id", i)),
                "video": o["video"],
                "query": o["description"].strip(),
                "spans": spans,
            }

    emit(rows(), args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, default_ext=".mp4"):
        sp.add_argument("--annotations", required=True, help="path to the benchmark annotation file")
        sp.add_argument("--out", help="output .jsonl (default: stdout)")
        sp.add_argument("--ext", default=default_ext, help=f"video file extension (default: {default_ext})")

    c = sub.add_parser("charades", help="Charades-STA (.txt)")
    common(c)
    c.add_argument("--csv", help="Charades_v1_<split>.csv, to attach clip durations")
    c.set_defaults(func=prep_charades)

    q = sub.add_parser("qvhighlights", help="QVHighlights (highlight_*_release.jsonl)")
    common(q)
    q.set_defaults(func=prep_qvhighlights)

    a = sub.add_parser("activitynet", help="ActivityNet-Captions (val_1.json etc.)")
    common(a)
    a.set_defaults(func=prep_activitynet)

    t = sub.add_parser("tacos", help="TACoS (2D-TAN json, frame timestamps) [experimental]")
    common(t, default_ext=".avi")
    t.add_argument("--fps", type=float, default=29.4, help="fallback fps if absent in json")
    t.set_defaults(func=prep_tacos)

    d = sub.add_parser("didemo", help="DiDeMo (*_data.json, 5s chunks) [experimental]")
    common(d)
    d.set_defaults(func=prep_didemo)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
