"""Compare per-frame masks between two bench_worker.py runs (e.g. eager vs backbone_only).

Loads the per-frame {obj_ids, masks} npz dumps from --dump-masks-dir (produced by
bench_worker.py's --dump-masks-dir option), matches objects by obj_id per frame, and
reports frame coverage, unmatched object IDs, and per-object mask IoU (using the same
pairwise_iou helper SAM3 already uses for its own evaluation code).

Usage:
    python scripts/compare_masks.py \
        --reference-dir outputs/bench/short_prefix_60/eager_0/masks \
        --candidate-dir outputs/bench/short_prefix_60/backbone_only_0/masks \
        --iou-threshold 0.90
"""

import argparse
import glob
import os
import sys

import numpy as np
import torch

SAM3_REPO = os.path.join(os.path.dirname(__file__), "..", "sam3")
sys.path.insert(0, SAM3_REPO)

from sam3.perflib.iou import pairwise_iou  # noqa: E402


def load_frame_dir(masks_dir):
    """Return {frame_idx: {obj_id: mask (H,W) bool}}."""
    frames = {}
    for path in sorted(glob.glob(os.path.join(masks_dir, "frame_*.npz"))):
        frame_idx = int(os.path.basename(path).split("_")[1].split(".")[0])
        data = np.load(path)
        obj_ids = data["obj_ids"]
        masks = data["masks"]
        frames[frame_idx] = {
            int(obj_id): masks[i] for i, obj_id in enumerate(obj_ids.tolist())
        }
    return frames


def _unmatched_areas(ref, cand, unmatched_ids):
    """Pixel area of each unmatched object's mask, in whichever side has it."""
    areas = {}
    for obj_id in unmatched_ids:
        mask = (ref or {}).get(obj_id)
        if mask is None:
            mask = (cand or {}).get(obj_id)
        areas[obj_id] = int(mask.sum()) if mask is not None else 0
    return areas


def compare(reference_frames, candidate_frames, area_tolerance_px=50):
    all_frame_idxs = sorted(set(reference_frames) | set(candidate_frames))
    per_frame_results = []
    all_ious = []

    for frame_idx in all_frame_idxs:
        ref = reference_frames.get(frame_idx)
        cand = candidate_frames.get(frame_idx)

        if ref is None or cand is None:
            unmatched_ids = sorted((ref or {}).keys()) + sorted((cand or {}).keys())
            unmatched_areas = _unmatched_areas(ref, cand, unmatched_ids)
            per_frame_results.append(
                {
                    "frame_idx": frame_idx,
                    "in_reference": ref is not None,
                    "in_candidate": cand is not None,
                    "unmatched_obj_ids": unmatched_ids,
                    "unmatched_obj_areas": unmatched_areas,
                    "unmatched_over_tolerance": [
                        oid
                        for oid in unmatched_ids
                        if unmatched_areas[oid] > area_tolerance_px
                    ],
                    "ious": {},
                }
            )
            continue

        ref_ids = set(ref.keys())
        cand_ids = set(cand.keys())
        common_ids = sorted(ref_ids & cand_ids)
        unmatched_ids = sorted(ref_ids ^ cand_ids)
        unmatched_areas = _unmatched_areas(ref, cand, unmatched_ids)

        ious = {}
        if common_ids:
            ref_stack = torch.from_numpy(np.stack([ref[i] for i in common_ids]))
            cand_stack = torch.from_numpy(np.stack([cand[i] for i in common_ids]))
            iou_matrix = pairwise_iou(cand_stack, ref_stack)
            for i, obj_id in enumerate(common_ids):
                iou_val = float(iou_matrix[i, i].item())
                ious[obj_id] = iou_val
                all_ious.append(iou_val)

        per_frame_results.append(
            {
                "frame_idx": frame_idx,
                "in_reference": True,
                "in_candidate": True,
                "unmatched_obj_ids": unmatched_ids,
                "unmatched_obj_areas": unmatched_areas,
                "unmatched_over_tolerance": [
                    oid
                    for oid in unmatched_ids
                    if unmatched_areas[oid] > area_tolerance_px
                ],
                "ious": ious,
            }
        )

    return per_frame_results, all_ious


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=str, required=True)
    parser.add_argument("--candidate-dir", type=str, required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.90)
    parser.add_argument(
        "--area-tolerance-px",
        type=int,
        default=50,
        help=(
            "an unmatched object ID only counts against PASS if its mask area "
            "(in pixels, in whichever run has it) exceeds this many pixels -- "
            "tolerates near-zero-area boundary dropouts (e.g. an object exiting "
            "the frame one frame earlier under compilation) without masking real "
            "coverage gaps. Set to 0 to require exact ID-set equality."
        ),
    )
    args = parser.parse_args()

    reference_frames = load_frame_dir(args.reference_dir)
    candidate_frames = load_frame_dir(args.candidate_dir)

    print(f"reference frames: {len(reference_frames)}  candidate frames: {len(candidate_frames)}")

    per_frame_results, all_ious = compare(
        reference_frames, candidate_frames, area_tolerance_px=args.area_tolerance_px
    )

    print(f"\n{'frame':>6} {'in_ref':>7} {'in_cand':>8} {'unmatched_ids':>15} {'areas':>20} {'ious'}")
    any_coverage_mismatch = False
    any_unmatched_over_tolerance = False
    for r in per_frame_results:
        if not (r["in_reference"] and r["in_candidate"]):
            any_coverage_mismatch = True
        if r["unmatched_over_tolerance"]:
            any_unmatched_over_tolerance = True
        ious_str = ", ".join(f"{k}:{v:.3f}" for k, v in r["ious"].items())
        areas_str = ", ".join(
            f"{k}:{v}px" for k, v in r["unmatched_obj_areas"].items()
        )
        print(
            f"{r['frame_idx']:>6} {str(r['in_reference']):>7} {str(r['in_candidate']):>8} "
            f"{str(r['unmatched_obj_ids']):>15} {areas_str:>20} {ious_str}"
        )

    if all_ious:
        median_iou = float(np.median(all_ious))
        min_iou = float(np.min(all_ious))
        mean_iou = float(np.mean(all_ious))
    else:
        median_iou = min_iou = mean_iou = float("nan")

    total_unmatched = sum(len(r["unmatched_obj_ids"]) for r in per_frame_results)
    total_unmatched_over_tolerance = sum(
        len(r["unmatched_over_tolerance"]) for r in per_frame_results
    )

    print("\n=== SUMMARY ===")
    print(f"frames compared: {len(per_frame_results)}")
    print(f"frame coverage mismatches: {any_coverage_mismatch}")
    print(
        f"unmatched object IDs: {total_unmatched} total, "
        f"{total_unmatched_over_tolerance} over the {args.area_tolerance_px}px "
        f"area tolerance"
    )
    print(f"per-object IoU count: {len(all_ious)}")
    print(f"median IoU: {median_iou:.4f}")
    print(f"mean IoU:   {mean_iou:.4f}")
    print(f"min IoU:    {min_iou:.4f}")

    passed = (
        not any_coverage_mismatch
        and not any_unmatched_over_tolerance
        and len(all_ious) > 0
        and median_iou >= args.iou_threshold
    )
    print(
        f"\nAGREEMENT CHECK (median IoU >= {args.iou_threshold}, full coverage, "
        f"no unmatched objects over {args.area_tolerance_px}px): "
        f"{'PASS' if passed else 'FAIL'}"
    )
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
