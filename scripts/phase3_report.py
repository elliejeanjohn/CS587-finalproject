"""Phase 3 analysis: summary table + cumulative-frames-vs-wall-time plot.

Reads one or more bench_runner.py run directories (outputs/bench/<run_id>/), each
holding summary.json plus per-trial frames.jsonl/result.json, and produces:
  - a CSV table: one row per planned (mode, trial) with cold status, second-session
    status, completed frames, elapsed time, second-session FPS, and peak VRAM.
  - a PNG plot: completed propagated frames (y) vs cumulative wall-clock time (x)
    for the cold run, one line per trial, colored by mode (fixed categorical order,
    all 5 trials shown as light lines per trial with the median-duration trial per
    mode drawn bold), with a vertical dashed line + label at the timeout bound.

Primary (270-frame) and short-prefix (60-frame) runs are kept visually and
table-wise distinguishable by an explicit `workload` column/label (derived from
each trial's own max_frames, not the run_id string) rather than assumed from
directory naming.

Does not invent data: a trial with no frames.jsonl (never launched, or killed
before any frame was logged) is plotted as a flat 0-frame line from t=0 to
its recorded elapsed time (or omitted from the plot, kept in the table) rather
than interpolated.

Usage:
    python scripts/phase3_report.py \
        --run-dir outputs/bench/phase3_formal_270frame \
        --timeout 1200 \
        --out-csv outputs/bench/phase3_formal_270frame/table.csv \
        --out-png outputs/bench/phase3_formal_270frame/cumulative_frames.png
"""

import argparse
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Fixed categorical hue order (dataviz skill reference palette, light mode).
# Mode -> slot: eager=blue (slot 1), backbone_only=aqua (slot 3), stock=orange
# (slot 2). Fixed order independent of which modes happen to be present/skipped
# in a given run, per the skill's "color follows the entity, never positional
# order" rule.
MODE_COLOR = {
    "eager": "#257de0",
    "backbone_only": "#00b894",
    "stock": "#f47230",
}
MODE_LABEL = {
    "eager": "eager",
    "backbone_only": "backbone-only compile",
    "stock": "stock compile",
}
MODE_ORDER = ["eager", "backbone_only", "stock"]


def load_run(run_dir):
    summary_path = os.path.join(run_dir, "summary.json")
    if not os.path.exists(summary_path):
        raise SystemExit(f"no summary.json under {run_dir}")
    with open(summary_path, "r") as f:
        return json.load(f)


def load_frames_jsonl(trial_dir):
    path = os.path.join(trial_dir, "frames.jsonl")
    if not os.path.exists(path):
        return []
    records = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def workload_label(max_frames):
    if max_frames is None:
        return "unknown"
    if max_frames >= 270:
        return f"primary ({max_frames}-frame)"
    return f"short-prefix ({max_frames}-frame)"


def _derive_cold_status(r):
    """bench_worker.py's single top-level `status` field conflates the cold
    run's outcome with the second session's (e.g. a cold run that completed
    every frame but then hit the *second-session* timeout is reported as
    overall status="timeout", which would wrongly exclude a perfectly good
    cold-time measurement from the cold-time table/plot). Derive cold_status
    from the cold-run-specific fields instead, and only fall back to the
    top-level status when those are inconclusive (e.g. the cold run itself
    never finished, so processed_frames/last_frame_idx are unset or short)."""
    status = r.get("status")
    max_frames = r.get("max_frames")
    processed = r.get("processed_frames")
    last_idx = r.get("last_frame_idx")
    cold_elapsed = r.get("launch_to_mask_seconds")
    # Expected total frame count is max_frames+1 (frame 0 through max_frames,
    # inclusive) when max_frames is given, matching bench_worker's own
    # max_frame_num_to_track semantics; fall back to just "did it complete
    # and record a last_frame_idx" when max_frames isn't set.
    expected_last_idx = max_frames - 1 if max_frames is not None else None
    cold_completed = (
        cold_elapsed is not None
        and last_idx is not None
        and (expected_last_idx is None or last_idx >= expected_last_idx)
    )
    if cold_completed:
        return "ok"
    if status in ("oom", "error"):
        return status
    if processed:
        return "timeout_partial"
    return status or "unknown"


def build_table(results, run_label):
    rows = []
    for r in results:
        mode = r["mode"]
        trial_idx = r["trial_idx"]
        cold_status = _derive_cold_status(r)
        second_fps = r.get("second_session_fps")
        error = r.get("error") or ""
        peak = r.get("peak_mem_mib_cold")
        second_peak = r.get("second_session_peak_mem_mib")
        elapsed = r.get("launch_to_mask_seconds")
        if elapsed is None:
            elapsed = r.get("parent_wall_elapsed_seconds")

        if second_fps is not None:
            second_status = "ok"
        elif "second session" in error:
            second_status = "timeout"
        elif cold_status == "ok":
            second_status = "skipped"
        else:
            second_status = "n/a (cold run did not complete)"

        rows.append(
            {
                "run_id": run_label,
                "workload": workload_label(r.get("max_frames")),
                "mode": mode,
                "trial": trial_idx,
                "cold_status": cold_status,
                "second_session_status": second_status,
                "completed_frames": r.get("processed_frames"),
                "last_frame_idx": r.get("last_frame_idx"),
                "elapsed_seconds": elapsed,
                "second_session_fps": second_fps,
                "peak_vram_mib_cold": peak,
                "second_session_peak_vram_mib": second_peak,
                "note": error,
            }
        )
    return rows


def write_csv(rows, out_csv):
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    fieldnames = [
        "run_id",
        "workload",
        "mode",
        "trial",
        "cold_status",
        "second_session_status",
        "completed_frames",
        "last_frame_idx",
        "elapsed_seconds",
        "second_session_fps",
        "peak_vram_mib_cold",
        "second_session_peak_vram_mib",
        "note",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def print_medians(rows):
    print(
        "\n=== medians by mode (cold-time stats: cold_status=ok trials; "
        "2nd-FPS stats: second_session_status=ok trials -- these counts can "
        "differ, e.g. a cold run that fully completed but then hit the "
        "second-session timeout counts for cold-time but not FPS) ==="
    )
    by_mode = {}
    for row in rows:
        if row["cold_status"] == "ok":
            by_mode.setdefault(row["mode"], []).append(row)
    header = (
        f"{'mode':16} {'n_cold_ok':9} {'median_cold_s':14} "
        f"{'n_2nd_ok':9} {'median_2nd_fps':15} {'median_peak_mib':16}"
    )
    print(header)
    for mode in MODE_ORDER:
        group = by_mode.get(mode)
        if not group:
            print(f"{mode:16} {'0':9} {'n/a':14} {'0':9} {'n/a':15} {'n/a':16}")
            continue
        colds = [g["elapsed_seconds"] for g in group if g["elapsed_seconds"] is not None]
        fpses = [g["second_session_fps"] for g in group if g["second_session_fps"] is not None]
        peaks = [g["peak_vram_mib_cold"] for g in group if g["peak_vram_mib_cold"] is not None]
        med_cold = f"{np.median(colds):.2f}" if colds else "n/a"
        med_fps = f"{np.median(fpses):.3f}" if fpses else "n/a"
        med_peak = f"{np.median(peaks):.1f}" if peaks else "n/a"
        print(
            f"{mode:16} {len(colds):<9} {med_cold:14} "
            f"{len(fpses):<9} {med_fps:15} {med_peak:16}"
        )


def plot_cumulative_frames(results, run_dir, timeout_sec, out_png, run_label):
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    ax.set_facecolor("#ffffff")
    fig.patch.set_facecolor("#ffffff")

    # Pick one "representative" trial per mode (the one closest to that mode's
    # own median elapsed time among status=ok trials) to draw bold; every other
    # trial for that mode is drawn as a light line so all planned trials stay
    # visible without visually dominating the chart (dataviz skill: show all
    # trials as light lines when not reducing to one aggregate line).
    elapsed_by_mode = {}
    for r in results:
        if r.get("status") == "ok" and r.get("launch_to_mask_seconds") is not None:
            elapsed_by_mode.setdefault(r["mode"], []).append(
                (r["trial_idx"], r["launch_to_mask_seconds"])
            )
    representative_trial = {}
    for mode, pairs in elapsed_by_mode.items():
        med = np.median([e for _, e in pairs])
        representative_trial[mode] = min(pairs, key=lambda p: abs(p[1] - med))[0]

    legend_handles = {}
    max_t = 0.0
    max_frames_seen = 0

    for r in results:
        mode = r["mode"]
        trial_idx = r["trial_idx"]
        trial_dir = r.get("trial_dir") or os.path.join(run_dir, f"{mode}_{trial_idx}")
        frames = load_frames_jsonl(trial_dir)
        color = MODE_COLOR.get(mode, "#666666")

        if frames:
            t = [0.0] + [f["t_rel_seconds"] for f in frames]
            n = list(range(len(frames) + 1))
        else:
            # No per-frame log at all (killed before frame 0, or missing) --
            # plot only the known endpoint, not an interpolated curve.
            elapsed = r.get("launch_to_mask_seconds") or r.get(
                "parent_wall_elapsed_seconds"
            )
            if elapsed is None:
                continue
            t = [0.0, elapsed]
            n = [0, r.get("processed_frames") or 0]

        max_t = max(max_t, t[-1])
        max_frames_seen = max(max_frames_seen, max(n))

        is_representative = representative_trial.get(mode) == trial_idx
        (line,) = ax.plot(
            t,
            n,
            color=color,
            linewidth=2.0 if is_representative else 1.0,
            alpha=1.0 if is_representative else 0.35,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3 if is_representative else 2,
        )
        if mode not in legend_handles:
            legend_handles[mode] = line

        # Mark timeout-killed endpoints explicitly.
        if r.get("status") == "timeout_killed":
            ax.scatter(
                [t[-1]],
                [n[-1]],
                color=color,
                s=36,
                marker="x",
                zorder=4,
                linewidths=2.0,
            )

    if timeout_sec is not None:
        ax.axvline(
            timeout_sec,
            color="#9c9c9c",
            linewidth=1.0,
            linestyle="--",
            zorder=1,
        )
        ax.text(
            timeout_sec,
            ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else max_frames_seen,
            f" timeout ({timeout_sec:.0f}s)",
            color="#666666",
            fontsize=9,
            va="top",
            ha="left",
        )
        max_t = max(max_t, timeout_sec)

    # Legend: bold line = median-duration trial per mode; thin lines = other
    # trials of that mode; x marker = parent-side timeout kill.
    ordered_modes = [m for m in MODE_ORDER if m in legend_handles]
    ax.legend(
        [legend_handles[m] for m in ordered_modes],
        [MODE_LABEL[m] for m in ordered_modes],
        loc="lower right",
        frameon=False,
        fontsize=10,
    )

    ax.set_xlabel("cumulative wall-clock time (s)", color="#191919", fontsize=11)
    ax.set_ylabel("completed propagated frames", color="#191919", fontsize=11)
    ax.set_title(
        f"Cold-run propagation progress — {run_label}\n"
        "(bold = median-duration trial per mode; thin = other trials of that mode; "
        "x = timeout-killed)",
        color="#191919",
        fontsize=11,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors="#666666")
    ax.grid(axis="y", color="#e5e5e5", linewidth=1.0, zorder=0)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        action="append",
        help="outputs/bench/<run_id> directory (repeat to combine primary + fallback runs)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="the cold-trial timeout bound used for this run, for the plot's vertical marker",
    )
    parser.add_argument("--out-csv", type=str, required=True)
    parser.add_argument("--out-png", type=str, required=True)
    args = parser.parse_args()

    all_rows = []
    for run_dir in args.run_dir:
        run_label = os.path.basename(os.path.normpath(run_dir))
        results = load_run(run_dir)
        rows = build_table(results, run_label)
        all_rows.extend(rows)
        print(f"\n=== {run_label}: {len(results)} trial(s) ===")
        print_medians(rows)

        png_path = (
            args.out_png
            if len(args.run_dir) == 1
            else os.path.join(
                os.path.dirname(args.out_png),
                f"{os.path.splitext(os.path.basename(args.out_png))[0]}_{run_label}"
                f"{os.path.splitext(args.out_png)[1]}",
            )
        )
        plot_cumulative_frames(results, run_dir, args.timeout, png_path, run_label)
        print(f"wrote {png_path}")

    write_csv(all_rows, args.out_csv)
    print(f"\nwrote {args.out_csv}")


if __name__ == "__main__":
    main()
