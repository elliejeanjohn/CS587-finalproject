# Selective Compilation for SAM 3 Video Inference

CS 587 final project. Tests whether compiling only SAM 3's vision backbone
reduces total launch-to-final-mask time, relative to Meta's stock
compilation policy and to eager execution, on a fixed 270-frame video clip.
See `report/main.tex` (build with `latexmk -pdf report/main.tex`, or any
LaTeX toolchain) for the full writeup: hypothesis, method, results, and
discussion.

## Build / setup

Requires an NVIDIA GPU, a Hugging Face account with access to
`facebook/sam3` approved, and Python 3.12 on Windows (this project's
pinned environment; Linux/macOS should work but are untested here).

```bash
# 1. Clone the pinned upstream SAM3 checkout (not tracked in this repo --
#    see .gitignore; nested .git history of its own).
git clone https://github.com/facebookresearch/sam3.git sam3
cd sam3 && git checkout 31cb7e624e4fe95301b1be1d4e809111593d2e45 && cd ..

# 2. Create and activate the venv, install SAM3's own requirements plus
#    this project's pinned versions (env_freeze.txt is the exact freeze
#    used for the reported results; a plain `pip install -e sam3/` will
#    get a working but not necessarily version-identical environment).
python -m venv .venv
.venv/Scripts/pip install -r env_freeze.txt   # Windows
# .venv/bin/pip install -r env_freeze.txt     # Linux/macOS

# 3. Authenticate with Hugging Face and confirm facebook/sam3 access is
#    approved (https://huggingface.co/facebook/sam3).
.venv/Scripts/hf.exe auth login

# 4. Re-apply the compile_backbone_only patch to the fresh sam3/ checkout
#    (gitignored, so not carried over by step 1 alone). The patch touches
#    three files; see report/main.tex Section 3.1 ("Design and
#    Implementation") for the exact change, or ask an agent with this
#    repo's MEMORY.md in context to re-apply it from that description.
```

The SAM3 checkpoint (`facebook/sam3`, snapshot
`3c879f39826c281e95690f02c7821c4de09afae7`, `sam3.pt`) downloads
automatically into the Hugging Face cache on first run of any script
below.

## Rerunning the experiments

All commands assume the venv above and run from the repository root.
Windows paths below use `.venv/Scripts/python.exe`; substitute
`.venv/bin/python` on Linux/macOS.

### Formal benchmark (primary result, Table 1 / Figure 1 in the report)

```bash
.venv/Scripts/python.exe scripts/bench_runner.py \
    --mode eager --mode backbone_only --mode stock \
    --max-frames 270 --trials 5 --timeout 1200 --alternate-order \
    --dump-masks --dump-masks-trial0-only --resume \
    --run-id phase3_formal_270frame
```

Produces `outputs/bench/phase3_formal_270frame/<mode>_<trial>/result.json`
(one per trial) and `summary.json` (all trials). `--resume` makes this
command safe to re-issue if interrupted: it skips any trial whose
`result.json` already has `status: ok` and only re-runs the rest (see
`scripts/bench_runner.py --help` for the exact semantics and a caveat
about re-running a trial whose non-`ok` status is itself a meaningful
result, as in `stock_0`'s second-session timeout -- see the report's
Results and Limitations sections).

Secondary (60-frame prefix) workload:

```bash
.venv/Scripts/python.exe scripts/bench_runner.py \
    --mode eager --mode backbone_only --mode stock \
    --max-frames 60 --trials 1 --timeout 750 \
    --dump-masks --run-id pilot_60frame_rerun
```

### Mask agreement (one comparison per mode pair)

Requires `--dump-masks` to have been set on trial 0 of each mode in the
run above.

```bash
.venv/Scripts/python.exe scripts/compare_masks.py \
    --reference-dir outputs/bench/phase3_formal_270frame/eager_0/masks \
    --candidate-dir outputs/bench/phase3_formal_270frame/backbone_only_0/masks \
    --iou-threshold 0.90 --area-tolerance-px 50

.venv/Scripts/python.exe scripts/compare_masks.py \
    --reference-dir outputs/bench/phase3_formal_270frame/eager_0/masks \
    --candidate-dir outputs/bench/phase3_formal_270frame/stock_0/masks \
    --iou-threshold 0.90 --area-tolerance-px 50

.venv/Scripts/python.exe scripts/compare_masks.py \
    --reference-dir outputs/bench/phase3_formal_270frame/backbone_only_0/masks \
    --candidate-dir outputs/bench/phase3_formal_270frame/stock_0/masks \
    --iou-threshold 0.90 --area-tolerance-px 50
```

### Figure and table generation

```bash
.venv/Scripts/python.exe scripts/phase3_report.py \
    --run-dir outputs/bench/phase3_formal_270frame \
    --timeout 1200 \
    --out-csv outputs/bench/phase3_formal_270frame/table.csv \
    --out-png outputs/bench/phase3_formal_270frame/cumulative_frames.png
```

Regenerates `table.csv` (the per-trial data behind Table 1) and
`cumulative_frames.png` (Figure 1) directly from the raw
`result.json`/`frames.jsonl` files already in that run directory --
rerunning this does not require rerunning the benchmark itself.

### Compiler recompile diagnostics

```bash
.venv/Scripts/python.exe scripts/bench_runner.py --mode stock \
    --max-frames 270 --trials 1 --timeout 1200 --no-second-session \
    --torch-logs recompiles \
    --run-id diag_recompiles_stock_270frame
```

`[__recompiles]`-tagged lines in the resulting
`outputs/bench/diag_recompiles_stock_270frame.log` (or the run-id you
pass) are confirmed guard-failure recompiles; `AUTOTUNE` lines are
kernel-selection logging on first use, not recompiles, and should not be
counted as the same thing.

### Frame-level stall detection

```bash
.venv/Scripts/python.exe scripts/frame_timing_report.py \
    outputs/bench/phase3_formal_270frame/stock_0/frames.jsonl
```

Flags any inter-frame delta over 5x that trial's own median delta
(excluding frame 0, which includes model build and first compile).

## Repository layout

- `sam3/` -- gitignored pinned upstream checkout (see Build/setup above).
- `scripts/` -- benchmark harness (`bench_runner.py`, `bench_worker.py`),
  analysis tools (`compare_masks.py`, `frame_timing_report.py`,
  `phase3_report.py`), and the original smoke test (`smoke_test.py`).
- `outputs/bench/` -- raw results. Small per-trial files
  (`result.json`, `frames.jsonl`, `overlay.png`) and derived summaries
  (`summary.json`, `table.csv`, `cumulative_frames.png`,
  `mask_comparisons/*.txt`) are tracked in git; large regenerable
  artifacts (`masks/*.npz` per-frame dumps, `inductor_cache/` compiler
  cache) are gitignored -- rerun the commands above to regenerate them.
- `docs/phase3_run_manifest.md` -- the frozen formal-experiment design
  (workload, timeout, run order) plus the full results/incident writeup
  from the formal run.
- `report/` -- the final report LaTeX source (`main.tex`,
  `references.bib`, `figures/`).
- `MEMORY.md` -- session-by-session development notes (design decisions,
  what was tried, open questions); not required reading to rerun the
  experiments, but has more detail than fits in this README or the report
  on specific implementation choices.
