"""Locate stalls in a bench_worker.py per-frame JSONL log via frame timestamps.

Reads --out-jsonl's frame log (frame_idx, t_rel_seconds per line), computes the
inter-frame time deltas, and flags any frame whose delta exceeds
--stall-multiplier times the median delta as a candidate stall. Frame 0's delta
(time from process launch, which includes model build / checkpoint load / the
first eager prompt, and for compiled modes the first compile) is reported but
excluded from the median/flagging baseline, since it is expected to dominate.

Read-only: does not re-run anything, just analyzes an existing frames.jsonl.

Usage:
    python scripts/frame_timing_report.py outputs/bench/pilot_60frame_20261204/stock_0/frames.jsonl
"""

import argparse
import json
import sys

import numpy as np


def load_frames(jsonl_path):
    records = []
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    records.sort(key=lambda r: r["frame_idx"])
    return records


def report(records, stall_multiplier=5.0):
    if len(records) < 2:
        return [], None

    deltas = []
    for prev, cur in zip(records, records[1:]):
        deltas.append(
            {
                "frame_idx": cur["frame_idx"],
                "t_rel_seconds": cur["t_rel_seconds"],
                "delta_seconds": cur["t_rel_seconds"] - prev["t_rel_seconds"],
            }
        )

    # frame 0's own delta (time from process launch) is reported separately and
    # excluded from the stall baseline -- it always includes model build/load
    # and (for compiled modes) the first compile, so it dominates by design.
    frame0 = records[0]
    baseline_deltas = [d["delta_seconds"] for d in deltas]
    median_delta = float(np.median(baseline_deltas)) if baseline_deltas else 0.0

    for d in deltas:
        d["flagged"] = (
            median_delta > 0 and d["delta_seconds"] > stall_multiplier * median_delta
        )

    return (
        [
            {
                "frame_idx": frame0["frame_idx"],
                "t_rel_seconds": frame0["t_rel_seconds"],
                "delta_seconds": frame0["t_rel_seconds"],
                "flagged": False,
                "note": "launch-to-first-frame (model build/load + first compile if any)",
            }
        ]
        + deltas,
        median_delta,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl_path", type=str)
    parser.add_argument(
        "--stall-multiplier",
        type=float,
        default=5.0,
        help="flag a frame if its delta exceeds this multiple of the median delta",
    )
    args = parser.parse_args()

    records = load_frames(args.jsonl_path)
    rows, median_delta = report(records, stall_multiplier=args.stall_multiplier)

    print(f"frames loaded: {len(records)}  median inter-frame delta: {median_delta:.4f}s")
    print(f"\n{'frame':>6} {'t_rel_s':>10} {'delta_s':>10} {'flagged':>8}  note")
    any_flagged = False
    for r in rows:
        if r["flagged"]:
            any_flagged = True
        print(
            f"{r['frame_idx']:>6} {r['t_rel_seconds']:>10.3f} {r['delta_seconds']:>10.3f} "
            f"{str(r['flagged']):>8}  {r.get('note', '')}"
        )

    print("\n=== SUMMARY ===")
    print(f"any stalls flagged (>{args.stall_multiplier}x median delta): {any_flagged}")
    if any_flagged:
        flagged_frames = [r["frame_idx"] for r in rows if r["flagged"]]
        print(f"flagged frame indices: {flagged_frames}")
    sys.exit(1 if any_flagged else 0)


if __name__ == "__main__":
    main()
