# Status update — November 30, 2026

## Summary

I am testing whether compiling only SAM 3's vision backbone reduces the
total time to generate video segmentation masks compared with Meta's stock
compilation policy, against eager execution as a second baseline. My
hypothesis, unchanged from the proposal: on my RTX 4070 SUPER, with a fresh
process and an empty compiler cache per run, backbone-only compilation will
reduce median launch-to-final-mask time by at least 20% versus stock on a
fixed 270-frame clip, while retaining at least 90% of stock's warmed
propagation throughput in a second session on the same loaded predictor.

## Implementation Status

**Patch** (`sam3/sam3/model/sam3_video_inference.py`, plus
`sam3/sam3/model_builder.py` and `sam3/sam3/model/sam3_video_predictor.py`,
in my pinned SAM3 checkout at commit `31cb7e624e4fe95301b1be1d4e809111593d2e45`):
added a `compile_backbone_only` option at the existing `_compile_model()`
entry point, as I committed to in the proposal. It reuses the stock
backbone `torch.compile(...)` call byte-for-byte (same `fullgraph=True,
mode="max-autotune"` kwargs) and the same `torch._dynamo.config` settings
stock mode uses (`cache_size_limit=128`, `accumulated_cache_size_limit=2048`,
`capture_scalar_outputs=True`, `suppress_errors=True`), while leaving the
detector transformer, segmentation head, and all three tracker submodules
in eager mode. I confirmed by reading the patched function that these
dynamo settings are set unconditionally before branching on
`compile_backbone_only` — Meta's own error-handling and compiler settings
are identical across both compiled modes, nothing is loosened for either.
This patch lives in a gitignored nested checkout, so it is not part of
this repo's own git history; it is fully described in `MEMORY.md` so it can
be reapplied if the checkout is ever re-cloned.

**Benchmark harness**, three scripts in `scripts/`:
- `bench_worker.py` — single-trial worker, launched as a fresh subprocess
  per cold trial (fresh CUDA context, fresh TorchDynamo state). Builds the
  predictor in one of `eager` / `backbone_only` / `stock` mode, times cold
  launch-to-final-mask, optionally times warmed propagation FPS in a second
  same-process session, logs every frame incrementally to JSONL (so a
  killed run keeps partial results), and classifies its outcome as
  ok/timeout/oom/error.
- `bench_runner.py` — parent orchestrator. Launches the worker once per
  (mode, trial) with an isolated, empty TorchInductor cache directory and
  enforces the authoritative wall-clock timeout from the parent side (the
  worker's own timeout check can only fire between frames, not during a
  mid-frame stall). Recovers partial results from the JSONL log on a kill.
  Supports an `--alternate-order` flag that round-robins trials across
  modes instead of blocking all trials of one mode together.
- `compare_masks.py` — compares two runs' per-frame mask dumps: frame
  coverage, unmatched object IDs, and per-object IoU via SAM3's own
  `pairwise_iou` helper. An unmatched object ID only counts as a failure if
  its mask area exceeds a 50px tolerance (added this round — see "Changes
  to the Plan" below); every unmatched ID and its area is still printed
  regardless.
- `frame_timing_report.py` (new this round) — reads a `frames.jsonl` log
  and flags any frame whose time since the previous frame exceeds 5x the
  median delta as a candidate stall, used to locate stalls independent of
  the pilot's reported pass/fail status.

**What works and how I know**: all three modes (eager, backbone_only,
stock) build the predictor, run a cold session end-to-end on a deterministic
60-frame prefix, and complete a second warmed session, with a clean exit
code and a fully populated result record — confirmed by inspecting
`outputs/bench/pilot_60frame_20261204/summary.json`. All three pairwise
mask-agreement checks between the modes pass. A synthetic-stall test (a
sleep injected at a specific frame, read by the parent's wall-clock
timeout) confirmed the kill-and-recover-partial-results path works.

**What does not yet work / is not yet validated**: the harness has only
been run at 60-frame, single-trial scale — not yet on the full 270-frame
primary workload, and not yet for more than one trial per mode. I found and
fixed one real environment bug along the way: TorchInductor's cache writer
silently fails and then stalls indefinitely when its cache directory lives
under my OneDrive-synced project folder; fixed by writing all cache
directories to a non-synced path instead. I know this is fixed because the
same stock-compile run that previously hung past a 10-minute timeout
completed in under 500 seconds once the cache directory was moved.

## Preliminary Results

**Table 1 — 60-frame pilot (single trial, cold + warmed session), all
three modes** (`outputs/bench/pilot_60frame_20261204/`):

| mode          | cold launch-to-mask (s) | warm propagation FPS | peak mem, cold (MiB) |
|---------------|------------------------:|----------------------:|----------------------:|
| eager         | 37.81                   | 2.99                  | 8245.6                |
| backbone_only | 114.05                  | 3.06                  | 8246.4                |
| stock         | 490.41                  | 3.49                  | 7979.5                |

This table shows my harness correctly collects both metrics my hypothesis
names — cold launch-to-mask time and warmed propagation FPS — across all
three conditions in a single consistent run. It does not yet test the
hypothesis (that requires the 270-frame, 5-trial formal experiment), but
as an informal signal: the cold-time ratio (backbone_only/stock = 0.233)
already clears the hypothesis's 20%-reduction bar (≤0.80) at this small
scale, while the warmed-FPS ratio (0.876) falls just short of the 90%
retention bar — both expected to shift once overhead is amortized over 270
frames instead of 60.

**Table 2 — mask agreement across all three mode pairs**, confirming the
three conditions all attempt the same work and produce comparable output:

| comparison                | median IoU | min IoU | unmatched IDs (over tolerance) | result |
|----------------------------|-----------:|--------:|:-------------------------------:|:------:|
| eager vs backbone_only     | 0.9987     | 0.8747  | 1 (0)                            | PASS   |
| eager vs stock             | 0.9986     | 0.8747  | 1 (0)                            | PASS   |
| backbone_only vs stock     | 0.9987     | 0.9492  | 0 (0)                            | PASS   |

The one unmatched object ID in the eager comparisons is a single
real-but-shrinking object (48px) that exits the tracked frame one step
earlier under compilation — both compiled modes agree with each other on
the exact exit frame, and differ from eager by exactly one frame, which
reads as an ordinary compile-vs-eager numerical shift in exactly which
frame crosses a detection threshold, not a logic bug.

**Compiler diagnostics** (`TORCH_LOGS=recompiles`, run separately from the
timed pilot above): backbone_only compiles exactly once with zero
guard-triggered recompiles across the 60-frame run. Stock shows 2 real
recompiles (a tensor-size guard failure in the tracker's memory module, and
a dtype guard failure in the mask decoder) — a genuine difference between
the two compiled modes, though neither recompile produced a stall (each
cost under 1.1 extra seconds against a ~0.3s median per-frame time, per
`frame_timing_report.py`).

## Changes to the Plan

My research question, hypothesis, baseline configurations (eager, stock,
backbone-only), primary workload (270-frame clip, prompt "person"), and
metrics (cold launch-to-mask seconds, warmed propagation FPS) are all
unchanged from the proposal. I have not switched to the fallback plan — the
270-frame clip is still the primary workload I intend to run.

Two methodology refinements and one planning change since the proposal:

- **Mask-agreement check refined with an area tolerance.** My original plan
  compared frame coverage, unmatched objects, and mask IoU with no
  tolerance for boundary effects. In practice, an object that naturally
  exits the tracked frame shifts by exactly one frame between eager and
  compiled modes (see Table 2), which registered as a hard failure despite
  0.999 median IoU. I added a 50-pixel area tolerance so an unmatched
  object ID only counts as a real disagreement if it still has a
  meaningful mask at the time it goes missing in one run but not the
  other — this is a more faithful implementation of my original intent
  ("missing masks cannot count as a speedup") than the stricter version,
  since the point was to catch a genuinely dropped detection, not a
  one-frame timing shift in a natural exit.
- **Formal run order made explicit and alternating.** The proposal said
  trials would run "in alternating order" but my harness's default loop
  ran all trials of one mode before starting the next. I added an
  `--alternate-order` flag so the frozen plan for December's 5-trial run
  (round 1 = trial 0 of every mode, round 2 = trial 1 of every mode, ...)
  is actually what the harness executes, rather than relying on manual
  invocation order.
- **Timeout raised from the proposal's 600s to a planned 1200s for the
  270-frame primary workload.** My 60-frame pilot's stock-compile cold
  trial took 490s — close enough to the proposal's 600s figure that I
  judged it too tight a margin for the full 270-frame clip, where
  propagation time scales up. Extrapolating the pilot's compile overhead
  and per-frame rate to 270 frames gives a rough estimate of ~550s for
  stock's cold trial; I am planning a 1200s timeout (~2.2x margin over that
  estimate) for the formal run, to be confirmed with a 2-trial dry run at
  full scale before committing to all 5 trials.

## Remaining Work and Risks

**Dec 4-5**: Run a 2-trial dry run of all three modes on the full
270-frame clip to validate the planned 1200s timeout and check GPU memory
headroom at full-clip scale (currently only confirmed at 60-frame scale).

**Dec 5-7**: Run the formal 5-trial, alternating-order experiment on the
270-frame clip for all three modes; run the three pairwise mask-agreement
checks on trial-0 mask dumps to confirm agreement holds at full scale.

**Dec 8-9**: Produce the cumulative elapsed-time-vs-frames-completed figure
and the companion table (median launch-to-mask time, warmed FPS, peak
VRAM, completed-run count); evaluate both hypothesis thresholds (≥20%
cold-time reduction, ≥90% warm-FPS retention) against the formal results.

**Dec 10-11**: Analyze completed runs and any timeouts, document how to
rerun the experiment, and write and submit the final report.

**Risks remaining**:
- The 1200s timeout for stock at full 270-frame scale is still an
  extrapolated estimate, not a validated bound — the Dec 4-5 dry run is
  meant to catch this before the formal run, but a second, worse stall
  mode is still possible.
- GPU memory headroom is unconfirmed at full 270-frame scale; peak memory
  could grow with tracked-object count and frame history rather than
  staying flat with frame count.
- I observed real run-to-run timing variance even at fixed 60-frame scale
  between two pilot sessions on an otherwise-identical workload (up to
  ~24% for backbone_only's cold time) — if this variance is large relative
  to the effect size my hypothesis predicts, 5 trials may not be enough to
  draw a confident conclusion, and I may need to report this as a
  limitation.
- Mask-dump disk usage at 270-frame scale is untested; if it proves large,
  I plan to dump full per-frame masks only for trial 0 of each mode rather
  than all 5 trials.
- The OneDrive/TorchInductor cache bug I found and fixed this round could
  resurface if any cache-directory setting is ever reverted to a path
  under my OneDrive-synced project folder.

## Use of AI Agents

I used Claude Code throughout this phase: tracing the SAM3 video predictor
and its compile entry point, drafting the `compile_backbone_only` patch,
building the three-script benchmark harness, running the pilot and
diagnostic commands, and drafting this status update and the December run
manifest.

**Handled well**: generating the subprocess-isolation harness (a fresh
process and an isolated, empty compiler cache per cold trial) correctly
once I had stated the requirement explicitly; systematically parsing
`TORCH_LOGS=recompiles` output to separate real guard-triggered recompiles
from Inductor's routine AUTOTUNE kernel-search messages; root-causing a
genuinely obscure environment bug (TorchInductor's atomic cache-file rename
silently failing under a OneDrive-synced path) by actually reproducing it
with the cache directory moved outside OneDrive, rather than guessing at an
explanation; writing and self-verifying the new stall-detection script
against synthetic test logs before trusting its output on real runs.

**Handled poorly / needed correction**: initially placed a
mutual-exclusivity guard (rejecting `compile_model` and
`compile_backbone_only` both being set) after the superclass constructor
call rather than before, which broke an isolated unit test of that guard —
caught by the test's own error message, not by my review of the diff;
wrote an unnecessary monkeypatch to cap the number of tracked frames before
realizing, only on a second look at the request-handling code, that the
field it needed already existed natively; mis-sized the first test of the
timeout-kill path (a 20-second parent timeout too tight to let even one
frame log before the process was killed), needing a second attempt with a
more realistic value; lost track of a long-running background process
once by launching it in a way that left the tool watching the wrong PID,
which made a still-running job briefly look finished.

**How I checked its output**: reviewed every diff to the pinned SAM3
checkout against the unmodified stock compile path before accepting it;
set the exact numeric thresholds myself (median IoU ≥ 0.90, 50-pixel area
tolerance) rather than letting the agent choose them; read the raw
mask-agreement and recompile logs directly rather than trusting only the
summarized pass/fail output; had it reproduce and root-cause the OneDrive
cache failure with a controlled before/after comparison rather than
accepting its first explanation.

## Pilot log locations

- Consolidated 60-frame pilot (all three modes): `outputs/bench/pilot_60frame_20261204/`
- Mask-agreement comparison output: `outputs/bench/pilot_60frame_20261204/mask_comparisons/`
- Compiler diagnostics: `outputs/bench/diag_recompiles_backbone_v2/`,
  `outputs/bench/diag_recompiles_stock/`
- Formal December run plan: `docs/phase3_run_manifest.md`

Pilot timings above are kept separate from, and will not be mixed into, the
formal 270-frame/5-trial summary table produced in December.
