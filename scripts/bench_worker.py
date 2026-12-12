"""Single-trial SAM3 benchmark worker (one fresh process per cold trial).

Builds the predictor in the requested mode (eager / backbone_only / stock), propagates
the given clip (optionally truncated to a short prefix), and reports:
  - cold launch-to-final-mask wall time
  - optional second-session warmed propagation FPS (same process, fresh session)
  - peak CUDA memory
  - per-frame incremental timing/obj-id log (JSONL, flushed per frame)
  - run status: ok / timeout / oom / error

Meant to be launched via subprocess by scripts/bench_runner.py, which enforces the
authoritative parent-side wall-clock timeout. This worker's own --timeout is a secondary,
best-effort check that can only fire between frames.

Usage:
    python scripts/bench_worker.py --mode backbone_only --max-frames 60 \
        --inductor-cache-dir outputs/bench/run1/backbone_only_0/inductor_cache \
        --out-json outputs/bench/run1/backbone_only_0/result.json \
        --out-jsonl outputs/bench/run1/backbone_only_0/frames.jsonl \
        --second-session --dump-masks-dir outputs/bench/run1/backbone_only_0/masks
"""

import argparse
import json
import os
import sys
import time

# TORCHINDUCTOR_CACHE_DIR and TORCH_LOGS must be set before torch is imported anywhere
# in this process (including transitively via sam3). Parse just the args we need for
# that up front, then do the heavy imports.
_early = argparse.ArgumentParser(add_help=False)
_early.add_argument("--inductor-cache-dir", type=str, default=None)
_early.add_argument("--torch-logs", type=str, default=None)
_early_args, _ = _early.parse_known_args()
if _early_args.inductor_cache_dir:
    os.makedirs(_early_args.inductor_cache_dir, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = _early_args.inductor_cache_dir
if _early_args.torch_logs:
    os.environ["TORCH_LOGS"] = _early_args.torch_logs

import numpy as np  # noqa: E402
import torch  # noqa: E402

SAM3_REPO = os.path.join(os.path.dirname(__file__), "..", "sam3")
sys.path.insert(0, SAM3_REPO)

from sam3.model_builder import build_sam3_video_predictor  # noqa: E402
from sam3.visualization_utils import save_masklet_image  # noqa: E402

VIDEO_PATH = os.path.join(SAM3_REPO, "assets", "videos", "0001")
MODE_KWARGS = {
    "eager": dict(compile=False, compile_backbone_only=False),
    "backbone_only": dict(compile=False, compile_backbone_only=True),
    "stock": dict(compile=True, compile_backbone_only=False),
}


class SoftTimeout(Exception):
    pass


def _frame_to_dict(frame_idx, t_rel, out):
    obj_ids = out["out_obj_ids"]
    masks = out["out_binary_masks"]
    return {
        "frame_idx": int(frame_idx),
        "t_rel_seconds": t_rel,
        "obj_ids": [int(x) for x in obj_ids.tolist()],
        "has_nonempty_mask": bool(masks.shape[0] > 0 and masks.any()),
    }


def _propagate(
    predictor,
    session_id,
    t_launch,
    jsonl_fh,
    timeout_sec,
    max_frame_num_to_track=None,
    dump_masks_dir=None,
    sleep_stall_frame=None,
    sleep_stall_seconds=0.0,
):
    """Consume propagate_in_video, logging per-frame to jsonl_fh. Returns
    (processed_frames, last_frame_idx, last_out, elapsed_since_t_launch)."""
    processed_frames = 0
    last_frame_idx = None
    last_out = None
    request = dict(type="propagate_in_video", session_id=session_id)
    if max_frame_num_to_track is not None:
        request["max_frame_num_to_track"] = max_frame_num_to_track
    for stream_resp in predictor.handle_stream_request(request=request):
        frame_idx = stream_resp["frame_index"]
        out = stream_resp["outputs"]

        # test-only hook: simulate a stall on a specific frame to exercise the
        # parent-side timeout-kill path cheaply, without needing a real GPU stall.
        if sleep_stall_frame is not None and frame_idx == sleep_stall_frame:
            time.sleep(sleep_stall_seconds)

        t_rel = time.monotonic() - t_launch
        processed_frames += 1
        last_frame_idx = frame_idx
        last_out = out

        if dump_masks_dir is not None:
            obj_ids = out["out_obj_ids"]
            masks = out["out_binary_masks"]
            np.savez(
                os.path.join(dump_masks_dir, f"frame_{frame_idx:05d}.npz"),
                obj_ids=obj_ids,
                masks=masks,
            )

        record = _frame_to_dict(frame_idx, t_rel, out)
        jsonl_fh.write(json.dumps(record) + "\n")
        jsonl_fh.flush()

        if timeout_sec is not None and t_rel > timeout_sec:
            raise SoftTimeout(
                f"propagation exceeded {timeout_sec}s after {processed_frames} frames"
                f" (last frame {last_frame_idx})"
            )

    elapsed = time.monotonic() - t_launch
    return processed_frames, last_frame_idx, last_out, elapsed


def run(args, t_launch):
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)
    if args.dump_masks_dir:
        os.makedirs(args.dump_masks_dir, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA is required for this benchmark"
    torch.cuda.reset_peak_memory_stats()

    build_kwargs = dict(MODE_KWARGS[args.mode])
    predictor = build_sam3_video_predictor(**build_kwargs)

    result = {
        "mode": args.mode,
        "max_frames": args.max_frames,
        "status": None,
        "launch_to_mask_seconds": None,
        "peak_mem_mib_cold": None,
        "last_frame_idx": None,
        "processed_frames": 0,
        "second_session_fps": None,
        "second_session_peak_mem_mib": None,
        "error": None,
    }

    with open(args.out_jsonl, "w") as jsonl_fh:
        try:
            response = predictor.handle_request(
                request=dict(type="start_session", resource_path=args.video_path)
            )
            session_id = response["session_id"]

            predictor.handle_request(
                request=dict(
                    type="add_prompt",
                    session_id=session_id,
                    frame_index=0,
                    text=args.prompt_text,
                )
            )

            processed_frames, last_frame_idx, last_out, elapsed = _propagate(
                predictor,
                session_id,
                t_launch,
                jsonl_fh,
                args.timeout,
                max_frame_num_to_track=args.max_frames,
                dump_masks_dir=args.dump_masks_dir,
                sleep_stall_frame=args.sleep_stall_frame,
                sleep_stall_seconds=args.sleep_stall_seconds,
            )
            torch.cuda.synchronize()
            elapsed = time.monotonic() - t_launch

            result["status"] = "ok"
            result["launch_to_mask_seconds"] = elapsed
            result["processed_frames"] = processed_frames
            result["last_frame_idx"] = last_frame_idx
            result["peak_mem_mib_cold"] = torch.cuda.max_memory_allocated() / 1024**2

            if last_out is not None and last_out["out_binary_masks"].shape[0] > 0:
                frame_path = os.path.join(args.video_path, f"{last_frame_idx}.jpg")
                overlay_path = args.overlay_path
                if overlay_path:
                    os.makedirs(os.path.dirname(overlay_path) or ".", exist_ok=True)
                    save_masklet_image(
                        frame_path,
                        last_out,
                        overlay_path,
                        alpha=0.5,
                        frame_idx=last_frame_idx,
                    )
                    result["overlay_path"] = overlay_path

            predictor.handle_request(
                request=dict(type="close_session", session_id=session_id)
            )

            if args.second_session:
                torch.cuda.reset_peak_memory_stats()
                response2 = predictor.handle_request(
                    request=dict(type="start_session", resource_path=args.video_path)
                )
                session_id2 = response2["session_id"]
                predictor.handle_request(
                    request=dict(
                        type="add_prompt",
                        session_id=session_id2,
                        frame_index=0,
                        text=args.prompt_text,
                    )
                )

                second_request = dict(
                    type="propagate_in_video", session_id=session_id2
                )
                if args.max_frames is not None:
                    second_request["max_frame_num_to_track"] = args.max_frames

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                second_frames = 0
                for stream_resp in predictor.handle_stream_request(
                    request=second_request
                ):
                    second_frames += 1
                    if (
                        args.second_session_timeout is not None
                        and (time.perf_counter() - t0) > args.second_session_timeout
                    ):
                        raise SoftTimeout(
                            f"second session exceeded {args.second_session_timeout}s"
                            f" after {second_frames} frames"
                        )
                torch.cuda.synchronize()
                t1 = time.perf_counter()

                predictor.handle_request(
                    request=dict(type="close_session", session_id=session_id2)
                )

                fps = second_frames / (t1 - t0) if second_frames > 0 else 0.0
                result["second_session_fps"] = fps
                result["second_session_frames"] = second_frames
                result["second_session_peak_mem_mib"] = (
                    torch.cuda.max_memory_allocated() / 1024**2
                )

        except SoftTimeout as e:
            result["status"] = "timeout"
            result["error"] = str(e)
        except torch.cuda.OutOfMemoryError as e:
            result["status"] = "oom"
            result["error"] = str(e)
        except Exception as e:
            result["status"] = "error"
            result["error"] = f"{type(e).__name__}: {e}"
            with open(args.out_json, "w") as f:
                json.dump(result, f, indent=2)
            raise

    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(parents=[_early], description=__doc__)
    parser.add_argument("--mode", choices=list(MODE_KWARGS), required=True)
    parser.add_argument("--video-path", type=str, default=VIDEO_PATH)
    parser.add_argument("--prompt-text", type=str, default="person")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="truncate propagation to this many frames (short-prefix workload)",
    )
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--out-jsonl", type=str, required=True)
    parser.add_argument("--overlay-path", type=str, default=None)
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="soft per-frame-checked timeout (seconds) for the cold propagation",
    )
    parser.add_argument(
        "--second-session",
        action="store_true",
        help="after the cold run, open a second session in this process and time warmed FPS",
    )
    parser.add_argument("--second-session-timeout", type=float, default=None)
    parser.add_argument(
        "--dump-masks-dir",
        type=str,
        default=None,
        help="if set, save per-frame {obj_ids, masks} npz files here (for mask comparison)",
    )
    parser.add_argument(
        "--sleep-stall-frame",
        type=int,
        default=None,
        help="test-only: sleep on this frame index to simulate a stall",
    )
    parser.add_argument("--sleep-stall-seconds", type=float, default=0.0)
    args = parser.parse_args()

    t_launch = time.monotonic()

    try:
        run(args, t_launch)
    except (SystemExit,):
        raise
    except torch.cuda.OutOfMemoryError:
        sys.exit(2)
    except SoftTimeout:
        sys.exit(3)
    except Exception:
        sys.exit(1)


if __name__ == "__main__":
    main()
