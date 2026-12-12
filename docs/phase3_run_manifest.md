# Phase 3 formal-experiment run manifest

Frozen before collecting formal results, per the Nov 22 proposal's Dec 1-5
milestone. This file fixes the workload, timeout, run order, and exact
commands for the 5-trial, 270-frame experiment so none of it is decided ad
hoc mid-run. Derived from the Dec 4 pilot (`outputs/bench/pilot_60frame_20261204/`)
— see `docs/status_update_2026-11-30.md` for the pilot results themselves.

## Workload

- **Primary workload**: the full 270-frame clip at `sam3/assets/videos/0001`
  (frames `0.jpg` through `269.jpg`), prompt `"person"`, frame-0 prompt start,
  propagating forward through the whole clip. This is the proposal's §3.1/4.1
  primary workload and is what the formal 5-trial comparison targets.
- **Fallback workload**: the 60-frame prefix (`--max-frames 60`, same clip and
  prompt) used throughout the Dec 4 pilot. Per proposal §5.2, this is used
  only if a mode (expected candidate: stock) cannot finish the full 270-frame
  clip within the timeout below across repeated attempts — in that case,
  report the timeout explicitly and fall back to eager-vs-backbone_only on
  the 60-frame prefix for the formal comparison instead of silently
  substituting a shorter clip.

## Timeout

**Chosen timeout: 1200 seconds**, applied uniformly to all three modes'
primary (270-frame) cold trials (even though eager/backbone_only finish in a
fraction of that) for a controlled, common bound across modes.

**Rationale** (extrapolated from the Dec 4 pilot's 60-frame cold-trial timings
and warmed second-session FPS, assuming compile overhead is a largely fixed
one-time cost and only propagation time scales with frame count):

| mode          | 60-frame cold (s) | warm FPS | est. fixed overhead (s) | est. 270-frame cold (s) |
|---------------|-------------------:|---------:|------------------------:|-------------------------:|
| eager         | 37.81              | 2.989    | 17.4                    | ~108                     |
| backbone_only | 114.05             | 3.060    | 94.1                    | ~182                     |
| stock         | 490.41             | 3.493    | 472.9                   | ~550                     |

The largest extrapolated estimate (stock, ~550s) leaves roughly 2.2x margin
under the chosen 1200s timeout. This is intentionally generous: the pilot's
single-trial stock estimate is noisy, and the Nov 22 proposal's earlier pilot
hit a 600s timeout on the full 270-frame clip (later partly attributed to the
OneDrive/TorchInductor cache bug documented in `MEMORY.md`'s Phase 2a entry —
not necessarily a true compile-time problem, but reason for caution regardless
since the true cause of that earlier timeout was never fully isolated).

**Fallback-workload timeout: 750 seconds** for 60-frame trials (more margin
than the pilot's own 600s budget, which left only ~110s of headroom for
stock's actual 490s runtime).

**This 1200s figure is an estimate, not a validated bound.** Before committing
to the full 5-trial run, do a `--trials 2` dry run (all three modes) and
confirm actual cold times stay comfortably under 1200s; adjust this file if
not.

## Five-round run order

**Alternating (round-robin) order**: round 1 = trial 0 of (eager,
backbone_only, stock) in that sequence, round 2 = trial 1 of the same three
modes, ... round 5 = trial 4. This spreads any time-of-day or GPU-thermal
drift evenly across modes rather than confounding it with mode (which a
mode-blocked order — all 5 eager trials, then all 5 backbone_only trials,
then all 5 stock trials — would risk).

**Harness fix made to support this**: `scripts/bench_runner.py`'s default
loop order was mode-outer/trial-inner (blocks all trials of one mode
together) — not what the frozen run order above requires. Added a
`--alternate-order` flag (round-robins `(mode, trial)` pairs as
`for trial_idx: for mode:` instead of `for mode: for trial_idx:`) so the
formal run gets the frozen order below without restructuring the default
behavior used by quick single-trial pilots/diagnostics.

## Provenance

- **sam3 commit**: `31cb7e624e4fe95301b1be1d4e809111593d2e45` (committed
  2026-11-17 01:32:39 -0800), pinned, gitignored nested checkout.
- **Local patch**: `compile_backbone_only` option added at the existing
  `_compile_model()` entry point (3 files: `sam3/sam3/model/sam3_video_inference.py`,
  `sam3/sam3/model_builder.py`, `sam3/sam3/model/sam3_video_predictor.py`) —
  full description in `MEMORY.md`'s "Phase 2a" session entry; not tracked by
  this repo's git history since `sam3/` is gitignored, so re-apply from that
  description if `sam3/` is ever re-cloned.
- **Checkpoint**: `facebook/sam3`, HuggingFace Hub snapshot
  `3c879f39826c281e95690f02c7821c4de09afae7`, file `sam3.pt`
  (3,450,062,241 bytes, downloaded 2026-11-22).
- **GPU**: NVIDIA GeForce RTX 4070 SUPER, compute capability (8, 9).
- **Driver**: NVIDIA 610.60.
- **OS**: Windows 10.0.26200.9974.
- **Python**: 3.12.10 (`.venv/Scripts/python.exe`).
- **PyTorch**: 2.10.0+cu128. **CUDA** (torch build): 12.8. **cuDNN**: 91002.

## Exact run commands

Dry run (recommended before the full 5 trials):

```
python scripts/bench_runner.py --mode eager --mode backbone_only --mode stock \
    --max-frames 270 --trials 2 --timeout 1200 --alternate-order \
    --dump-masks --run-id phase3_dryrun_270frame
```

Formal 5-trial run (primary, 270-frame clip):

```
python scripts/bench_runner.py --mode eager --mode backbone_only --mode stock \
    --max-frames 270 --trials 5 --timeout 1200 --alternate-order \
    --dump-masks --run-id phase3_formal_270frame
```

Fallback (only if the full clip proves infeasible for one or more modes):

```
python scripts/bench_runner.py --mode eager --mode backbone_only --mode stock \
    --max-frames 60 --trials 5 --timeout 750 --alternate-order \
    --dump-masks --run-id phase3_formal_60frame_fallback
```

Mask-agreement check (run once per mode-pair after the formal run):

```
python scripts/compare_masks.py \
    --reference-dir outputs/bench/phase3_formal_270frame/eager_0/masks \
    --candidate-dir outputs/bench/phase3_formal_270frame/backbone_only_0/masks \
    --iou-threshold 0.90 --area-tolerance-px 50
# repeat for eager-vs-stock and backbone_only-vs-stock
```

(`--dump-masks` only needs to run on trial 0 of each mode for the
mask-agreement check — not required on every one of the 5 trials, since the
hypothesis concerns timing/throughput, and mask agreement is a sanity check,
not a per-trial statistic. `--dump-masks` can be dropped from trials 1-4 to
save disk if the full-clip npz dumps prove large; not yet measured at
270-frame scale.)
