"""Parent-side SAM3 benchmark orchestrator.

Launches scripts/bench_worker.py as a fresh subprocess per (mode, trial), each with
its own isolated/empty TorchInductor cache directory, and enforces the authoritative
wall-clock timeout from the parent side (the worker's own --timeout is only a
best-effort, between-frames check; this is the real bound, since a stall can happen
mid-frame on the GPU).

On a parent-side kill, partial results are recovered from the worker's flushed JSONL
frame log so a trial always produces a result record, never nothing.

IMPORTANT: TorchInductor's cache writer uses an atomic rename that silently fails
(FileNotFoundError mid-rename, then the compiled kernel never lands and the frame
stalls indefinitely) when the cache directory lives under a OneDrive-synced path. This
project's root is under OneDrive, so cache dirs default to a non-synced location
(%LOCALAPPDATA%\\Temp\\sam3_bench_cache) instead of under outputs/ -- do not point
--inductor-cache-dir back under the project root.

Usage:
    python scripts/bench_runner.py --mode eager --mode backbone_only --mode stock \
        --max-frames 60 --trials 1 --timeout 600 --run-id short_prefix_check
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
PYTHON = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")
WORKER = os.path.join(os.path.dirname(__file__), "bench_worker.py")
OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs", "bench")
# Must NOT be under the (OneDrive-synced) project root -- see module docstring.
DEFAULT_CACHE_ROOT = os.path.join(
    os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
    "Temp",
    "sam3_bench_cache",
)


def _last_jsonl_record(jsonl_path):
    if not os.path.exists(jsonl_path):
        return None
    last = None
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                last = line
    if last is None:
        return None
    return json.loads(last)


def run_trial(
    mode,
    trial_idx,
    run_dir,
    max_frames,
    timeout_sec,
    second_session,
    second_session_timeout,
    prompt_text,
    torch_logs,
    dump_masks,
    sleep_stall_frame=None,
    sleep_stall_seconds=0.0,
    resume=False,
):
    trial_dir = os.path.join(run_dir, f"{mode}_{trial_idx}")
    run_id = os.path.basename(run_dir)

    out_json = os.path.join(trial_dir, "result.json")
    out_jsonl = os.path.join(trial_dir, "frames.jsonl")
    overlay_path = os.path.join(trial_dir, "overlay.png")
    dump_masks_dir = os.path.join(trial_dir, "masks") if dump_masks else None

    if resume and os.path.exists(out_json):
        with open(out_json, "r") as f:
            existing = json.load(f)
        if existing.get("status") == "ok":
            print(
                f"\n=== skipping {mode} trial {trial_idx} "
                f"(resume: already completed with status=ok) ==="
            )
            return existing
        print(
            f"\n=== re-running {mode} trial {trial_idx} "
            f"(resume: prior status={existing.get('status')!r}, not ok) ==="
        )

    # Kept outside the (OneDrive-synced) project tree -- see module docstring.
    inductor_cache_dir = os.path.join(
        DEFAULT_CACHE_ROOT, run_id, f"{mode}_{trial_idx}"
    )
    # ignore_errors: a stale cache dir from a much earlier attempt under this
    # run_id (e.g. before a long system-sleep gap, or a prior crashed trial)
    # can have entries removed out from under us by OS temp-cleanup/AV --
    # don't let a FileNotFoundError here abort the whole multi-trial run.
    shutil.rmtree(inductor_cache_dir, ignore_errors=True)
    os.makedirs(inductor_cache_dir, exist_ok=True)

    cmd = [
        PYTHON,
        WORKER,
        "--mode",
        mode,
        "--inductor-cache-dir",
        inductor_cache_dir,
        "--out-json",
        out_json,
        "--out-jsonl",
        out_jsonl,
        "--overlay-path",
        overlay_path,
        "--prompt-text",
        prompt_text,
    ]
    if max_frames is not None:
        cmd += ["--max-frames", str(max_frames)]
    if second_session:
        cmd += ["--second-session"]
        if second_session_timeout is not None:
            cmd += ["--second-session-timeout", str(second_session_timeout)]
    if torch_logs:
        cmd += ["--torch-logs", torch_logs]
    if dump_masks_dir:
        cmd += ["--dump-masks-dir", dump_masks_dir]
    if sleep_stall_frame is not None:
        cmd += [
            "--sleep-stall-frame",
            str(sleep_stall_frame),
            "--sleep-stall-seconds",
            str(sleep_stall_seconds),
        ]

    print(f"\n=== launching {mode} trial {trial_idx} ===")
    print(" ".join(cmd))

    launch_time = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT)
    try:
        proc.wait(timeout=timeout_sec)
        killed = False
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        killed = True
    wall_elapsed = time.monotonic() - launch_time

    if os.path.exists(out_json):
        with open(out_json, "r") as f:
            result = json.load(f)
    else:
        result = {
            "mode": mode,
            "max_frames": max_frames,
            "status": None,
            "launch_to_mask_seconds": None,
            "processed_frames": 0,
            "last_frame_idx": None,
        }

    if killed:
        last_record = _last_jsonl_record(out_jsonl)
        result["status"] = "timeout_killed"
        result["parent_wall_elapsed_seconds"] = wall_elapsed
        if last_record is not None:
            result["last_frame_idx"] = last_record["frame_idx"]
            result["processed_frames"] = result.get("processed_frames") or 0

    result["trial_idx"] = trial_idx
    result["returncode"] = proc.returncode
    result["trial_dir"] = trial_dir

    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        action="append",
        choices=["eager", "backbone_only", "stock"],
        required=True,
        help="repeat for multiple modes",
    )
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="parent-side authoritative wall-clock timeout (seconds) per cold trial",
    )
    parser.add_argument("--second-session", action="store_true", default=True)
    parser.add_argument("--no-second-session", dest="second_session", action="store_false")
    parser.add_argument("--second-session-timeout", type=float, default=300.0)
    parser.add_argument("--prompt-text", type=str, default="person")
    parser.add_argument("--torch-logs", type=str, default=None)
    parser.add_argument(
        "--dump-masks",
        action="store_true",
        help="dump per-frame masks for mask-agreement comparison",
    )
    parser.add_argument(
        "--dump-masks-trial0-only",
        action="store_true",
        help=(
            "with --dump-masks, only dump on trial_idx==0 of each mode (not every "
            "trial). Mask agreement is a one-time sanity check, not a per-trial "
            "statistic, and full-270-frame dumps are large (~300MB-1GB per trial) "
            "-- this avoids multiplying that cost by --trials for no benefit to the "
            "timing dataset."
        ),
    )
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "if a trial's result.json already exists under this --run-id with "
            "status=ok, skip re-running it (reuse its existing result instead). "
            "Any other status (timeout_killed, timeout, oom, error, or missing) "
            "is re-run. Lets an interrupted multi-trial run be restarted without "
            "overwriting earlier successful trials or repeating them. CAUTION: "
            "a trial whose non-ok status is itself a meaningful, reportable "
            "result (e.g. a genuine second-session timeout on an otherwise-"
            "successful cold run) will be silently re-run and overwritten too "
            "-- if you need to preserve that result while regenerating a "
            "different failed/corrupted trial, move the trial you want to "
            "keep's directory aside first, or run that one trial alone under "
            "a separate --run-id and merge the result directory in by hand."
        ),
    )
    parser.add_argument(
        "--alternate-order",
        action="store_true",
        help=(
            "round-robin trials across modes (round 1 = trial 0 of every mode in "
            "--mode order, round 2 = trial 1 of every mode, ...) instead of the "
            "default mode-outer/trial-inner order (all trials of mode 1, then all "
            "trials of mode 2, ...). Use this for the formal multi-trial experiment "
            "to spread any time-of-day/thermal drift evenly across modes."
        ),
    )
    parser.add_argument(
        "--sleep-stall-frame",
        type=int,
        default=None,
        help="test-only: inject a sleep stall at this frame idx (applies to all modes/trials)",
    )
    parser.add_argument("--sleep-stall-seconds", type=float, default=0.0)
    args = parser.parse_args()

    run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUT_ROOT, run_id)
    os.makedirs(run_dir, exist_ok=True)

    if args.alternate_order:
        # round-robin: trial 0 of every mode, then trial 1 of every mode, ...
        order = [
            (mode, trial_idx)
            for trial_idx in range(args.trials)
            for mode in args.mode
        ]
    else:
        # default: all trials of mode 1, then all trials of mode 2, ...
        order = [
            (mode, trial_idx) for mode in args.mode for trial_idx in range(args.trials)
        ]

    all_results = []
    for mode, trial_idx in order:
        dump_masks_this_trial = args.dump_masks and not (
            args.dump_masks_trial0_only and trial_idx != 0
        )
        result = run_trial(
            mode,
            trial_idx,
            run_dir,
            args.max_frames,
            args.timeout,
            args.second_session,
            args.second_session_timeout,
            args.prompt_text,
            args.torch_logs,
            dump_masks_this_trial,
            sleep_stall_frame=args.sleep_stall_frame,
            sleep_stall_seconds=args.sleep_stall_seconds,
            resume=args.resume,
        )
        all_results.append(result)
        # Write the summary incrementally (not just at the end) so a later
        # --resume invocation, or manual inspection after an interruption,
        # always sees every trial completed so far.
        summary_path = os.path.join(run_dir, "summary.json")
        with open(summary_path, "w") as f:
            json.dump(all_results, f, indent=2)

    summary_path = os.path.join(run_dir, "summary.json")

    print("\n=== SUMMARY ===")
    header = (
        f"{'mode':14} {'trial':5} {'status':14} {'launch_to_mask_s':18} "
        f"{'2nd_fps':10} {'peak_mib':10} {'last_frame':10}"
    )
    print(header)
    for r in all_results:
        ltm = r.get("launch_to_mask_seconds")
        fps = r.get("second_session_fps")
        peak = r.get("peak_mem_mib_cold")
        print(
            f"{r['mode']:14} {r['trial_idx']:<5} {str(r['status']):14} "
            f"{('%.2f' % ltm) if ltm is not None else 'n/a':18} "
            f"{('%.2f' % fps) if fps is not None else 'n/a':10} "
            f"{('%.1f' % peak) if peak is not None else 'n/a':10} "
            f"{str(r.get('last_frame_idx')):10}"
        )
    print(f"\nFull results: {summary_path}")


if __name__ == "__main__":
    main()
