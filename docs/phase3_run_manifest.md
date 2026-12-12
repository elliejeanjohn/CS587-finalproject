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

**Dry-run validation (2026-12-12, `outputs/bench/phase3_dryrun_270frame/`,
2 trials/mode, full 270-frame clip, `--dump-masks` on every trial — not yet
trial-0-only, since that flag didn't exist until after this run)**: all 6
trials completed with `status: ok`, no timeouts, no OOMs.

| mode          | cold trial 0 (s) | cold trial 1 (s) | cold median (s) | 2nd-session FPS (0, 1) | peak VRAM cold (MiB) |
|---------------|------------------:|------------------:|------------------:|:------------------------|----------------------:|
| eager         | 129.78            | 130.77            | 130.27            | 2.4677, 2.4380          | 10333.5               |
| backbone_only | 225.42            | 221.22            | 223.32            | 2.0442, 2.5533          | 10339.8               |
| stock         | 695.61            | 673.55            | 684.58            | 2.7955, 2.8465          | 10055.4               |

**Timeout holds with wide margin**: the slower of the two stock cold trials
(695.61s) leaves 504.4s (42.0%) of headroom under the 1200s bound — **no
change to the 1200s timeout**. The pre-dry-run extrapolation (~550s,
assuming fixed compile overhead + linear propagation scaling from the
60-frame pilot) undershot the real 270-frame median by +24.5%; extrapolation
from a 60-frame sample was evidently not reliable for stock specifically
(compile overhead is apparently not as purely fixed/frame-count-independent
as assumed — plausibly due to mid-video autotuning triggered by the primary
workload's actual length, per the Nov 22 proposal's own observation of
mid-video autotuning on the full clip). Still comfortably under budget either
way, so the manifest's timeout stands unchanged.

**Informal hypothesis-ratio check on this dry-run data** (n=2 per mode, not
yet the formal 5-trial sample): cold-time ratio backbone_only/stock =
0.3262 (hypothesis wants <=0.80 — met, consistent with every prior
60-frame pilot sample); warm-FPS ratio backbone_only/stock = 0.8149
(hypothesis wants >=0.90 — not met, consistent with every prior 60-frame
pilot sample, 0.876-0.887). Not conclusive at n=2; the formal 5-trial run is
what the hypothesis test actually rests on.

**Mask-dump disk cost at full 270-frame scale** (measured on `eager_0`,
which had the most objects/largest dump of the three modes): ~950MB for a
single trial's full `masks/` dump (`backbone_only_0`: ~321MB). This confirms
the trial-0-only mask-dump decision below (not yet implemented when this dry
run started) — dumping on all 5 trials of all 3 modes would be several GB
for no benefit to the timing dataset.

**Harness change made after this dry run**: added `--dump-masks-trial0-only`
to `bench_runner.py` (combine with `--dump-masks`) — only trial_idx==0 of
each mode gets its masks dumped; trials 1-4 skip the (large, redundant)
per-frame npz dump while still producing full timing/FPS/VRAM results. Also
added `--resume` (skip any trial whose `result.json` already has
`status: ok` under the given `--run-id`; re-run anything else) so an
interrupted formal run can be restarted without re-doing completed trials
or losing them — not exercised yet (the dry run completed without
interruption), but in place before the formal run starts in case 15 trials
at ~90+ total minutes hits something mid-run.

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

Formal 5-trial run (primary, 270-frame clip). `--dump-masks-trial0-only`
limits the (large, ~300MB-1GB/trial) per-frame npz dump to trial 0 of each
mode only, per the dry-run disk-cost finding above. `--resume` is safe to
include from the start (a no-op on a fresh `--run-id`) and lets the same
command be re-issued to continue after an interruption without re-running
or losing completed trials:

```
python scripts/bench_runner.py --mode eager --mode backbone_only --mode stock \
    --max-frames 270 --trials 5 --timeout 1200 --alternate-order \
    --dump-masks --dump-masks-trial0-only --resume \
    --run-id phase3_formal_270frame
```

Fallback (only if the full clip proves infeasible for one or more modes):

```
python scripts/bench_runner.py --mode eager --mode backbone_only --mode stock \
    --max-frames 60 --trials 5 --timeout 750 --alternate-order \
    --dump-masks --dump-masks-trial0-only --resume \
    --run-id phase3_formal_60frame_fallback
```

Mask-agreement check (run once per mode-pair after the formal run, using
each mode's trial-0 dump):

```
python scripts/compare_masks.py \
    --reference-dir outputs/bench/phase3_formal_270frame/eager_0/masks \
    --candidate-dir outputs/bench/phase3_formal_270frame/backbone_only_0/masks \
    --iou-threshold 0.90 --area-tolerance-px 50
# repeat for eager-vs-stock and backbone_only-vs-stock
```

Report generation (table + cumulative-frames-vs-time plot, after the
formal run and, if triggered, the fallback run):

```
python scripts/phase3_report.py \
    --run-dir outputs/bench/phase3_formal_270frame \
    --timeout 1200 \
    --out-csv outputs/bench/phase3_formal_270frame/table.csv \
    --out-png outputs/bench/phase3_formal_270frame/cumulative_frames.png
# if the fallback ran too, pass both --run-dir flags in one invocation
# (phase3_report.py combines them into one CSV, with separate PNGs per
# run, and keeps them distinguishable via the table's workload column)
```

(`--dump-masks` only needs to run on trial 0 of each mode for the
mask-agreement check — not required on every one of the 5 trials, since the
hypothesis concerns timing/throughput, and mask agreement is a sanity check,
not a per-trial statistic. `--dump-masks` can be dropped from trials 1-4 to
save disk if the full-clip npz dumps prove large; not yet measured at
270-frame scale.)

---

## Formal results (2026-12-12)

All 5 trials/mode (15 total) attempted on the primary 270-frame workload,
alternating order, 1200s timeout, as frozen above. **No fallback to the
60-frame prefix was needed** — every mode finished every cold trial within
budget with wide margin.

### Incidents during the run (both resolved; see below for how each affects the dataset)

1. **System sleep corrupted `stock_2`'s first attempt.** Windows' idle
   sleep timeout was 1500s (25 min) on both AC and DC power — unnoticed
   until `stock_2` (a ~780-1030s trial) returned `launch_to_mask_seconds:
   12572.61`. Per-frame timestamp analysis showed frame 0 already at
   t=12360.61s (contradicts an immediate process launch) and five
   consecutive frames (265-269) sharing one identical timestamp (a
   post-wake burst) — conclusive evidence of a multi-hour suspend mid-run,
   not a real compute measurement. **Fix applied immediately**:
   `powercfg /change standby-timeout-ac 0` and `-dc 0` (sleep disabled
   entirely) before any further trials ran; no recurrence in the remaining
   12 trials. **Data handling**: the contaminated directory was preserved
   as `stock_2_CONTAMINATED_sleep_artifact/` (not deleted) and `stock_2`
   was regenerated by running that one trial alone, in isolation, under a
   separate `--run-id` (`phase3_formal_270frame_stock2only`), then merged
   into the main run directory by hand (its `trial_idx`/path fields in
   `result.json` corrected to match) once validated clean. The regenerated
   `stock_2` (1028.80s cold) is a legitimate measurement — its frame-158/159
   stall duration (176.6s) is consistent with the other 4 stock trials (see
   finding 2 below), not inflated by any residual sleep effect.
   - **Harness bug found during cleanup**: re-running a trial under
     `--resume` crashed the whole orchestrator (`shutil.rmtree`
     `FileNotFoundError`) when the stale inductor-cache directory from the
     sleep-affected attempt had entries already removed out from under it
     (plausibly by OS temp cleanup during the extended idle period). Fixed
     in `bench_runner.py`: `shutil.rmtree(..., ignore_errors=True)`.
   - **`--resume` scope caveat discovered, documented, not yet further
     fixed**: `--resume`'s "re-run anything not status=ok" semantics would
     have silently overwritten `stock_0`'s legitimate timeout result
     (finding 3 below) if it had been used naively to patch in the
     `stock_2` fix — caught before that happened; `stock_2` was instead
     regenerated via an isolated single-trial run under a separate run-id
     and merged by hand, specifically to avoid touching `stock_0`. Added a
     CAUTION note to `--resume`'s `--help` text so this doesn't recur.

2. **Every stock trial stalls ~119-183s at frames 157/158→159 — a real,
   reproducible compile-scope finding, not noise.** `frame_timing_report.py`
   flagged frames 158-159 in **all 5** stock trials (stock_0: 123.0s
   combined stall; stock_1: 119.4s; stock_2: 176.6s; stock_3: 122.2s;
   stock_4: 182.7s). Cross-referencing `frames.jsonl`'s per-frame
   `obj_ids` shows the cause: object ID 1 drops out of tracking at frame
   156 and returns at frame 160, in **both** eager and stock — a legitimate
   scene event (not a bug), identical between modes. In eager this
   object-count change (which alters downstream tensor shapes) costs
   nothing extra. In stock compile mode it triggers a real guard-failure
   recompile (per the proposal's own §2.2 mechanism: "compilation overhead
   can occur during a video, after earlier frames have already used
   compiled code"), adding ~120-180s mid-video. `backbone_only` shows this
   effect far less: 4 of 5 trials flagged zero stalls at all; one trial
   (`backbone_only_1`) flagged a much smaller stall (~6s, at a *different*
   frame, tied to a *new* object ID appearing rather than an existing one
   disappearing) — consistent with Phase 2b's compiler-diagnostics finding
   that backbone-only's narrower compile scope mostly avoids the
   guard-failure recompiles stock's broader scope incurs. **This explains
   why the dry-run/manifest's 60-frame-based extrapolation (~550s)
   undershot the real 270-frame stock median (781.56s) by +24.5%+: the
   60-frame pilot clip never reached frame 158, so it never saw this
   recompile cost at all.**

3. **`stock_0`'s cold run is a valid, complete measurement; its
   second-session (warm) FPS measurement is a genuine, reportable
   timeout, kept as such rather than re-run.** Cold run: 684.05s, all 270
   frames, `peak_mem_mib_cold` recorded normally — a clean cold-time data
   point. Second session: timed out at 195/270 frames after the 300s
   second-session budget (`"error": "second session exceeded 300.0s after
   195 frames"`, ≈0.65 fps vs. 2.69-2.82 fps on every other stock trial's
   second session). `bench_worker.py`'s single top-level `status` field
   conflates cold-run and second-session outcomes, so this trial's overall
   `status` reads `"timeout"` even though its cold run succeeded —
   `phase3_report.py` derives `cold_status`/`second_session_status`
   separately from the cold-run-specific fields (`processed_frames`,
   `last_frame_idx`, `launch_to_mask_seconds`) precisely so this trial's
   cold time isn't wrongly dropped from the cold-time dataset. Root cause
   of the second-session-only slowdown not isolated (the worker does not
   log a per-frame timestamp series for the second session the way it does
   for the cold run); not reproduced in `stock_1`/`stock_3`/`stock_4`'s
   second sessions, so treated as an isolated anomaly rather than a
   systematic property of stock mode, pending a cause.

### Results table

Full table: `outputs/bench/phase3_formal_270frame/table.csv` (one row per
trial, `cold_status`/`second_session_status` separated as above, `note`
column carries the second-session timeout detail for `stock_0`). Plot:
`outputs/bench/phase3_formal_270frame/cumulative_frames.png` (all 5 trials
per mode as light lines, median-duration trial bold, 1200s timeout marked;
shows the stock stall plateau directly as a visible flat segment partway up
each orange line).

| mode | n cold ok | median cold (s) | cold range (s) | n 2nd-session ok | median 2nd FPS | 2nd FPS range | median peak VRAM cold (MiB) |
|---|---:|---:|---|---:|---:|---|---:|
| eager | 5/5 | 127.39 | 125.28 - 130.02 | 5/5 | 2.511 | 2.448 - 2.527 | 10333.5 |
| backbone_only | 5/5 | 202.28 | 198.20 - 219.41 | 5/5 | 2.553 | 2.053 - 2.572 | 10339.8 |
| stock | 5/5 | 781.56 | 684.05 - 1028.80 | 4/5 (stock_0 2nd-session timed out) | 2.768 | 2.694 - 2.823 | 10055.4 |

All trials completed all 270 frames on their cold run (full coverage, no
partial/truncated runs). Peak allocated VRAM across every mode/trial stayed
in a narrow 10.05-10.34 GiB band, comfortably under the RTX 4070 SUPER's
12 GiB budget (max observed margin ~1.9 GiB, min ~1.95 GiB — no mode came
close to OOM).

### Hypothesis check (both thresholds required)

- **Cold median ratio, backbone_only/stock**: 202.28 / 781.56 = **0.2588**
  (hypothesis requires ≤0.80) — **MET**, by a wide margin, consistent with
  every prior pilot sample (0.233-0.326 across 60-frame and dry-run data).
- **Warm 2nd-session FPS median ratio, backbone_only/stock**: 2.553 / 2.768
  = **0.9222** (hypothesis requires ≥0.90) — **MET**. This is a reversal
  from every 60-frame pilot sample (0.876-0.887, all short of 0.90) and
  from the dry run's n=2 sample (0.8149) — the full 270-frame, 5-trial
  formal dataset is the first to clear this threshold.
- **Overall: both thresholds met on the formal 5-trial, 270-frame primary
  workload — the hypothesis is supported.**

**Caveat on the FPS ratio's robustness**: the *median* ratio (0.9222)
clears 0.90, but the *mean*-based ratio does not (2.4566/2.7635 = 0.8890).
This gap traces to a single outlier: `backbone_only_1`'s 2nd-session FPS
(2.053) sits well below its 4 siblings (2.53-2.57), while stock's 4 valid
2nd-session FPS values are tightly clustered (2.69-2.82, no comparable
outlier). The hypothesis is stated in terms of medians (matching the
proposal's own §4.2 "median launch-to-final-mask time, warmed propagation
FPS"), so the median result is the one that governs — but the mean-based
near-miss means this finding is not fully robust to a single trial's
variance, and would benefit from additional trials in a future session to
confirm whether 0.92 or something closer to 0.89 is the more representative
ratio. `backbone_only_1`'s outlier cause is not isolated (no per-frame
second-session log exists to localize it).

### Mask agreement (trial-0 dumps, full 270-frame clip)

All three mode-pairs PASS (median IoU ≥0.90, full frame coverage, no
unmatched object IDs over the 50px area tolerance) — commands and full
per-frame output in `outputs/bench/phase3_formal_270frame/mask_comparisons/`:

| pair | median IoU | mean IoU | unmatched IDs (over tolerance) | verdict |
|---|---:|---:|---:|---|
| eager vs backbone_only | 0.9989 | 0.9861 | 1 (0) | PASS |
| eager vs stock | 0.9987 | 0.9849 | 2 (0) | PASS |
| backbone_only vs stock | 0.9985 | 0.9837 | 1 (0) | PASS |

All three comparisons show isolated per-frame 0.000 IoU values for one
object at a handful of scattered frames (e.g. frame 189, 192, 210 in the
eager-vs-backbone_only comparison) while every other tracked object stays
≥0.98 at those same frames — consistent with a single object's mask being
transiently empty on one side (e.g. a brief occlusion) rather than a
systematic mask-quality problem; median/mean IoU stay high and no unmatched
ID exceeds the area tolerance, so this does not affect the PASS verdict.

### Harness changes made this session

- `scripts/bench_runner.py`: added `--resume` (skip trials already
  `status=ok` under the given `--run-id`; re-run anything else — with a
  documented scope caveat, see above), `--dump-masks-trial0-only` (combine
  with `--dump-masks` to only dump the large per-frame npz on trial 0 of
  each mode), incremental `summary.json` writes after every trial (not
  just at the end, so a crash mid-run still leaves a readable summary of
  everything completed so far), and the `shutil.rmtree(...,
  ignore_errors=True)` fix for the stale-cache-dir crash.
- **New `scripts/phase3_report.py`**: generates the required table (CSV)
  and cumulative-propagated-frames-vs-wall-time plot (PNG) from one or more
  run directories. Separates `cold_status` from `second_session_status`
  per-trial (see finding 3 above for why this matters), labels each row's
  workload (primary/short-prefix) from its own `max_frames` rather than
  assuming from the run-id string, and never interpolates missing data —
  a trial with no per-frame log is plotted only at its known start/end
  points, not as a smooth curve. Validated against the existing 60-frame
  pilot data before trusting it on formal data: reproduced the pilot's
  exact known cold-time/FPS/VRAM numbers from MEMORY.md.
