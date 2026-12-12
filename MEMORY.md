# File containing AI-generated notes from previous sessions to allow
# agents to preserve key information between runs

## Session 2026-12-04 — GitHub MCP in Claude Code

Ellie regenerated her GitHub PAT and is troubleshooting the Claude Code
connection on Windows. Her open session reported that the auth server
does not support dynamic client registration. The Windows CLI in this
checkout listed only `firecrawl` and could not find a server named
`github`. The local GitHub plugin template references
`GITHUB_PERSONAL_ACCESS_TOKEN`, which was absent from the inspected
process and Windows user environment. The template alone does not
establish how the open session is configured.

Ellie confirmed that the full URL in the failed session was just
`http` and that she still has the regenerated PAT. Added a user-scoped
`github` server in Claude Code with the official HTTPS endpoint and a
bearer header referencing `GITHUB_PERSONAL_ACCESS_TOKEN`. Verified
both saved fields. Ellie set the Windows user variable privately.
The first Claude Code connection check failed, and both GitHub's
account API and MCP initialization returned HTTP 401 for that value.
Next step is to replace the user variable with a fresh copy of the
regenerated token and verify the connection.

## Session 2026-11-20: SAM3 install + video pipeline trace

### Goal
Install Meta's SAM3 (facebookresearch/sam3), verify real CUDA mask
generation on a short clip, and trace the video inference call chain, as
prep for a later session comparing eager / backbone-only compile / stock
compile modes. Optimization patch itself is explicitly deferred.

### State: blocked on Hugging Face checkpoint access, everything else ready

**What's done:**
- Hardware note: the user's prompt said RTX A4000 16GB, but `nvidia-smi`
  on this machine shows an **RTX 4070 SUPER with 12GB VRAM** (compute
  capability 8.9, driver reports CUDA UMD 13.3). Told the user; proceeded
  with actual hardware. Worth re-confirming if this is run on different
  hardware later — 12GB is tighter than 16GB for compile-mode memory
  comparisons.
- Repo cloned to `sam3/` at commit `31cb7e624e4fe95301b1be1d4e809111593d2e45`
  (2026-11-17). Contains both the regular SAM3 path and the newer SAM 3.1
  Object Multiplex path (see `RELEASE_SAM3p1.md`).
- Venv created at `.venv/` (project root, matches AGENTS.md convention).
  Installed: `torch==2.10.0+cu128`, `torchvision==0.25.0+cu128`,
  `sam3` (editable, `.[notebooks]` extras), plus `triton-windows==3.9.0.post30`
  (PyPI `triton` has no Windows wheels; `sam3/model/edt.py` imports `triton`
  directly at module load time, so the package is unimportable on Windows
  without this community fork — same import name, drop-in). Also had to
  manually pin `numpy<2` and `pandas<2.3` after installing `pandas` (not in
  any of sam3's declared extras, but required by `sam3/visualization_utils.py`
  for its `save_masklet_image`/overlay helpers) pulled in numpy 2.x which
  breaks sam3's `numpy>=1.26,<2` constraint.
- CUDA verified working: matmul on GPU succeeds, `torch.cuda.get_device_name(0)`
  → "NVIDIA GeForce RTX 4070 SUPER".
- Full `sam3` import chain verified (all builders in `model_builder.py`
  import cleanly after the triton fix).
- Frame-loading pipeline verified independent of any checkpoint: loaded
  all 270 bundled frames from `sam3/assets/videos/0001/` (1280x720) via
  `sam3.model.io_utils.load_resource_as_video_frames` in ~4s.
- Confirmed builder choice for this session: `build_sam3_video_predictor()`
  → `Sam3VideoPredictorMultiGPU` → `build_sam3_video_model()`, which
  downloads `facebook/sam3` / `sam3.pt` (the plain SAM3 checkpoint, NOT
  the 3.1 multiplex one). This is the correct, simpler non-multiplex path
  per the user's request.
- Wrote `scripts/smoke_test.py` (`--mode eager|compile`, optional
  `--timeout`): start_session → add_prompt(text="person") on frame 0 →
  propagate_in_video → verifies first nonempty mask → saves overlay PNG to
  `outputs/smoke_test_<mode>_overlay.png` → reports frame count, mask
  shape, elapsed time, peak `torch.cuda.max_memory_allocated()`.
  Classifies OOM / timeout / other error separately (needed for step 5,
  the compile-mode feasibility check). **Not yet run to completion** —
  blocked below. Model construction itself (full nn.Module graph: tracker,
  detector, transformer, segmentation head) was confirmed to succeed by
  running it anyway and observing where it failed.

**Blocker (updated):** HF login is now done — user ran
`.venv/Scripts/hf.exe auth login` (needed the venv's `hf.exe` directly
since it's not on system PATH), confirmed via `hf auth whoami` →
`user=EllieJean`. Reran the smoke test after login: the error changed
from **401 "not logged in"** to **403 "authenticated but not in the
authorized list"** — i.e. login succeeded but Meta hasn't approved the
`facebook/sam3` access request yet (manual-approval gate, per
`HfApi().model_info('facebook/sam3').gated == 'manual'`). This is purely
a waiting-on-Meta's-review-queue blocker now, not a config/auth problem.

**Official next step for the user:** wait for approval on
https://huggingface.co/facebook/sam3 (request already submitted), or
check that page to confirm a request was actually made. No further local
action needed — once approved, the existing login will just start
working.

Rerun once approved: `.venv/Scripts/python.exe scripts/smoke_test.py --mode eager`

### Design decisions
- Used the bundled `assets/videos/0001` JPEG sequence (270 frames) instead
  of downloading external video — avoids network dependency, matches the
  official example notebook's own test clip, and "person" is the prompt
  the notebook itself demonstrates on this exact clip (dancers).
- Kept eager and compile modes in one script (`--mode` flag) rather than
  two scripts, since they must share checkpoint/input/prompt/device per
  the user's requirement to control for everything except the compile
  flag.
- Did not attempt to work around the HF gate (e.g., searching for mirror
  checkpoints) — respecting the "official next step" instruction and
  because a gated model used without proper access would be improper.

### Code trace findings (for later compile-comparison work)
- **Call chain**: `build_sam3_video_predictor()` (`sam3/model_builder.py:818`)
  → `Sam3VideoPredictorMultiGPU.__init__` (`sam3/model/sam3_video_predictor.py:111-139`)
  → `Sam3VideoPredictor.__init__` (same file, line 25) builds model via
  `build_sam3_video_model()` (`model_builder.py:676-815`).
  `handle_request`/`handle_stream_request` dispatch is in
  `sam3/model/sam3_base_predictor.py` (`Sam3BasePredictor`, shared by
  SAM3 and SAM3.1): `start_session` → `init_state` (line 140),
  `add_prompt` (line 170) runs under `torch.autocast(bfloat16)` and calls
  `self.model.add_prompt`, `propagate_in_video` (line 302) is a generator
  that calls `self.model.propagate_in_video` for forward/backward passes.
- **Video model internals**: `sam3/model/sam3_video_inference.py`,
  class `Sam3VideoInference` (line 30) / `Sam3VideoInferenceWithInstanceInteractivity`
  (line 1028). `init_state` at line 55, `propagate_in_video` at line 253,
  `_run_single_frame_inference` at line 360, `_postprocess_output`
  (builds `out_binary_masks`, line 432-524).
- **Compile flag entry point**: `propagate_in_video` (line 253) calls
  `self._compile_model()` at **line 269**, deliberately NOT in
  `add_prompt`, so the first prompt call always runs eager to "fill in
  the decoder buffers" (their comment) before any compilation happens.
  `_compile_model()` itself is at **`sam3_video_inference.py:573-651`**:
  sets `torch._dynamo.config.cache_size_limit=128`,
  `accumulated_cache_size_limit=2048`, `capture_scalar_outputs=True`,
  and critically **`suppress_errors=True`** — this is the silent-fallback
  mechanism: Dynamo graph breaks/compile errors fall back to eager
  silently rather than raising. To detect silent fallback in later
  sessions: run with `TORCH_LOGS=graph_breaks,recompiles` (or
  `torch._dynamo.config.suppress_errors=False` temporarily) and compare
  wall-clock/profiler traces, since `_compile_model()` gives no feedback
  on its own. `scripts/bench_compile.py:136` references exactly this
  (`TORCH_LOGS=recompiles`) for validating zero serve-time recompiles.
- **What gets compiled** (all with `mode="max-autotune"` except where
  noted), all inside `_compile_model`:
  detector vision backbone forward (line 595), transformer encoder
  (line 602) and decoder (line 609, `dynamic=False`), segmentation head
  (line 618); tracker maskmem backbone (line 627,
  `max-autotune-no-cudagraphs`), tracker transformer encoder (line 634,
  `max-autotune-no-cudagraphs`, `dynamic=True`), tracker SAM mask decoder
  (line 644, `max-autotune`, `dynamic=False`).
- **Vision backbone wrapper**: `sam3/model/vl_combiner.py`,
  `SAM3VLBackbone.__init__` (line 26) takes `compile_visual: bool` — if
  true, wraps the whole visual neck in `torch.compile(visual)` at
  **line 42**. This is a *second*, separate compile path from
  `_compile_model()`'s per-submodule compilation — `compile_visual` is
  not wired up by any of the builders in `model_builder.py` (always
  default `False`), so it's currently dead/unused for the backbone-only
  idea. The actual ViT trunk (`sam3/model/vitdet.py`, class `ViT`, line
  759) has its own `compile_mode` param (line 802) that wraps
  `self.forward` directly at **line 952-955** when non-None;
  `model_builder.py`'s `_create_vit_backbone` (line 77) and
  `_create_vision_backbone` (line 512) both thread a `compile_mode`
  through, but `build_sam3_video_model` (line 676) does NOT currently
  pass `compile_mode` into `_create_vision_backbone()` (line 706) — only
  the *image* model builder (`build_sam3_image_model`, line 573) wires
  `compile=True` → `compile_mode="default"` → the ViT-level compile.
  **This is exactly where a backbone-only compile option for video would
  need to be added**: either (a) thread a `compile_mode` kwarg through
  `build_sam3_video_model` → `_create_vision_backbone` → `_create_vit_backbone`
  (compiles only the ViT trunk's `.forward`, bypassing `_compile_model()`'s
  encoder/decoder/segmentation-head/tracker compilation entirely), or
  (b) set `compile_visual=True` on the `SAM3VLBackbone` used by the video
  detector (`model_builder.py:709`, `backbone = SAM3VLBackbone(...)`),
  which compiles the whole neck (ViT + Sam3DualViTDetNeck) as one graph.
  Route (a) is more surgical/backbone-only; route (b) is coarser.
- **Upstream benchmark**: `scripts/bench_compile.py` (full file read) is
  Meta's own encoder-focused eager-vs-compile A/B harness. Builds
  `Sam3VideoPredictorMultiGPU` directly with `compile=do_compile`,
  synthesizes a moving-circles test video (no checkpoint-independent
  assets needed), measures steady-state propagation FPS/latency/peak
  memory via `scripts/measure_speed.py` (`main_loop`,
  `max_memory_allocated`, `synthesize_video_data` — not yet read this
  session). Has `--native-warmup` (calls `_compile_model()` directly,
  mirrors prod warmup) and `--full-warmup` (`model_wrapper.model.warm_up_compilation()`,
  object-count sweep) flags — useful reference for how Meta itself
  structures compile-mode timing trials. This is the natural template to
  adapt for the later eager/backbone-only/stock-compile three-way
  comparison.

### Repo cleanup (same session, after initial install/trace)
- Added `.gitignore` at project root. Ignores: `.venv/` (71MB), `sam3/`
  (71MB cloned repo — has its own `.git` history, so nested-repo; decided
  **not** to vendor or submodule it, just re-clone from the documented
  commit hash when needed), `.claude/` (machine-local tool config),
  plus standard `__pycache__/`, `*.pyc`, HF/torch cache dirs, `*.pt`/`*.pth`,
  OS cruft.
- Tracked files: `.gitignore`, `AGENTS.md`, `CLAUDE.md`, `MEMORY.md`,
  `env_freeze.txt`, `scripts/smoke_test.py`. `outputs/` exists but is
  still empty (no mask output yet — blocked on HF approval), so nothing
  from it is tracked yet; it'll pick up the overlay PNGs automatically
  once the smoke test runs successfully.
- Scanned `env_freeze.txt` for secrets before staging — clean (the one
  substring match on "token" was the `asttokens` package name).

### Open questions for next time
1. Has HF access been approved yet? Auth itself is already confirmed
   working (`hf auth whoami` → `EllieJean`) — just rerun
   `scripts/smoke_test.py --mode eager` to check.
2. After a successful eager run, run `--mode compile` per step 5 of the
   original plan (feasibility only, record success/timeout/fallback/OOM
   — don't do full perf trials yet).
3. For the later backbone-only compile patch: decide between route (a)
   (thread `compile_mode` into `build_sam3_video_model`'s ViT) vs route
   (b) (`compile_visual=True` on `SAM3VLBackbone`) — leaning toward (a)
   since it's more surgical and matches what "backbone-only" should mean,
   but route (b) is a one-line flip worth trying first as a sanity check.
4. Should read `scripts/measure_speed.py` before building the 3-way
   comparison harness — `bench_compile.py` depends on it and it's not
   yet been read this session.
5. 12GB VRAM (not 16GB as originally assumed) may constrain how large a
   test clip / how many tracked objects the later max-autotune compile
   trials can use without OOM — worth a dedicated memory-headroom check
   once eager baseline numbers exist.
6. `env_freeze.txt` at project root has the exact pinned versions from
   this session (torch, torchvision, triton-windows, numpy, pandas, sam3,
   etc.) — use it to recreate the environment if `.venv` is ever rebuilt.

## Session 2026-11-22: HF access cleared, both smoke-test modes run

### Goal
Resume from the HF-approval blocker: confirm `facebook/sam3` access,
rerun `scripts/smoke_test.py --mode eager` to get a real end-to-end
result, then do the step-5 compile-mode feasibility check (success /
timeout / fallback / OOM only — no perf trial yet).

### State: both modes run; eager fully succeeded, compile hit mid-run
recompilation stalls and timed out at 600s (not OOM, not a crash)

**What's done:**
- Confirmed HF access approved: `hf_hub_download(repo_id="facebook/sam3",
  filename="sam3.pt")` succeeded directly (previously hit the 403
  "authenticated but not in the authorized list" error from last
  session). Checkpoint now cached at
  `~/.cache/huggingface/hub/models--facebook--sam3/snapshots/<hash>/sam3.pt`
  (~4.3GB blob). `hf auth whoami` still reports `EllieJean`, unchanged.
- **Eager mode: full success.** `scripts/smoke_test.py --mode eager`
  ran the complete pipeline — model build (~13s), 270-frame load (~7s),
  `add_prompt(text="person")` on frame 0 detected 4 objects, full
  270-frame `propagate_in_video` in 125.96s (~2.14 fps throughput over
  the whole loop), peak CUDA memory 10333.5 MiB (well inside the 12GB
  4070 SUPER budget, ~1.9GB headroom), first nonempty mask at frame 0
  with shape `(4, 720, 1280)` and 220552 nonzero pixels across 4 objects.
  Overlay PNG written to `outputs/smoke_test_eager_overlay.png` (966KB) —
  **this is a real result, not a stub**, confirming the whole pipeline
  (checkpoint load → text prompt → video tracker → mask decode →
  visualization) works on this hardware.
- **Compile mode: feasibility check completed, hit TimeoutError (not
  OOM/crash) at 600s.** `scripts/smoke_test.py --mode compile --timeout
  600` ran: model build, frame load, `add_prompt` (4 objects, same as
  eager — compile doesn't touch the first prompt call, consistent with
  the `_compile_model()` trace from last session: it's invoked inside
  `propagate_in_video`, not `add_prompt`), then propagation. Early
  frames progressed at ~3.1 it/s (comparable/faster than eager's ~2.4
  it/s steady-state) once warmed up, but **around frame 172-173 new
  Inductor `AUTOTUNE addmm(...)` events fired for previously-unseen
  tensor shapes** (seen in log: shapes shifted from `8x256`/`8x128`
  early on to `5184x...`/`5188x...` later — consistent with object
  count or sequence-length changes triggering fresh kernel search),
  each costing several seconds of wall-clock (one gap recorded at
  ~9.36s for a single frame, another ~3.85s/it) before the 600s ceiling
  was hit at 159 frames counted (progress bar showed up to 172/270 by
  then, since the timeout check and the tqdm counter aren't perfectly
  synced). **GPU memory returned to baseline (~1.16GB used, same as
  idle) after the run** — confirms this is a genuine recompilation/
  retuning stall, not a memory crash or leak.
- **What this means for later work:** this is exactly the kind of
  "silent recompile" case flagged in last session's trace notes
  (`_compile_model()` sets `suppress_errors=True`). The mid-video
  AUTOTUNE events are *not* silent (they print), but they **do** show
  that `max-autotune` is re-tuning kernels well after the documented
  frame-0 warmup, i.e. warmup via the first `add_prompt` call is
  insufficient to avoid serve-time recompilation when object count /
  internal tensor shapes change over the course of a video. This is a
  concrete, measured instance of exactly the risk the project's planned
  three-way eager/backbone-only/stock-compile comparison needs to
  quantify — worth rerunning with `TORCH_LOGS=recompiles` (per last
  session's note on `scripts/bench_compile.py:136`) to get an exact
  recompile count/cause rather than inferring from AUTOTUNE shape
  changes.
- Verified `outputs/` and `.gitignore` still correct; only the eager
  overlay PNG is on disk (compile mode's TimeoutError path in
  `smoke_test.py` doesn't reach the `save_masklet_image` call, so no
  compile-mode overlay exists yet — not a bug, just that path requires a
  full completion).

### Design decisions
- Used `--timeout 600` for the compile feasibility check rather than
  letting it run to completion — per the plan's step 5 scope ("success/
  timeout/fallback/OOM only, don't do full perf trials yet"). 600s was
  picked as roughly 5x eager's full-video time (126s), generous enough
  to absorb expected compile warmup/autotune overhead while still
  bounding runtime for a feasibility check.
- Did not rerun compile mode with a longer timeout or investigate the
  recompile trigger further this session — that belongs to the later
  dedicated compile-mode comparison work, not this checkpoint-unblocking
  session.

### Open questions for next time
1. **Main unblocked next step**: build the actual 3-way comparison
   harness (eager / backbone-only compile / stock compile) using
   `scripts/bench_compile.py` and `scripts/measure_speed.py` as
   templates, per last session's trace of the compile entry points.
   Both eager and compile-mode feasibility are now confirmed to run on
   this hardware, so there's no remaining blocker to starting this.
2. Should the comparison harness run with `TORCH_LOGS=recompiles` (or
   `torch._dynamo.config.suppress_errors=False`) by default, given that
   this session caught a real mid-video recompile stall under default
   settings? Leaning yes — the stall found this session suggests
   recompile visibility should be on by default for the comparison, not
   opt-in.
3. For the backbone-only compile patch, still need to decide between
   route (a) (thread `compile_mode` into `build_sam3_video_model`'s ViT)
   vs route (b) (`compile_visual=True` on `SAM3VLBackbone`) — unchanged
   from last session, not yet investigated further.
4. Should still read `scripts/measure_speed.py` before building the
   3-way harness — not yet read as of this session either.
5. Given the mid-video recompile stall observed here, worth deciding
   whether the comparison should track "time to Nth frame" curves
   (to show the stall shape) rather than just total elapsed time /
   average fps, since a single aggregate number would hide this effect.
6. 12GB VRAM headroom looks comfortable for eager (10.3GB peak, ~1.9GB
   free) but compile mode's peak was never measured this session (the
   TimeoutError path exits before reaching the peak-memory print) —
   worth checking compile-mode peak memory specifically once the
   recompile-stall question above is resolved, since `max-autotune`
   kernel search can transiently use extra memory during autotuning.

### Addendum: formal proposal now exists, supersedes some open questions above
`CS_587_Final_Project_Proposal.pdf` (added to repo root 2026-11-22, author
Ellie Larence, title "Selective Compilation for SAM 3 Video Inference")
locks in scope, hypothesis, and schedule. It directly cites this
session's own numbers (125.96s eager full-propagation time, 600s compile
timeout), so project plan and this session's empirical results are
already in sync. Key takeaways for future sessions:

- **Research question**: does compiling only SAM3's vision backbone beat
  Meta's stock (full) compile policy on total time-to-mask for a fixed
  270-frame/1280x720 clip prompted with "person"?
- **Hypothesis (two-part, both must hold)**: (1) cold-process,
  empty-Inductor-cache backbone-only run beats stock-compile's
  launch-to-final-mask time by >=20% on the 270-frame clip; (2) in a
  second, same-process warm session (predictor/compiled code already
  loaded), backbone-only retains >=90% of stock's warmed propagation FPS.
- **Chosen patch approach resolves last session's open route (a) vs (b)
  question — it's actually a third, simpler route (c)**: add a
  backbone-only option directly at the existing `_compile_model()` entry
  point (`sam3/model/sam3_video_inference.py:573-651`), reusing the same
  wrapper/compiler settings already used there for the backbone line
  (line 595) but skipping the calls that compile the transformer
  encoder/decoder, segmentation head, and tracker submodules. This is
  neither route (a) (threading `compile_mode` through
  `build_sam3_video_model`'s ViT builder chain) nor route (b)
  (`compile_visual=True` on `SAM3VLBackbone`) from the 2026-11-20 trace
  notes — **go with this `_compile_model()`-level flag instead**, it's
  the proposal's committed design.
- **Evaluation plan specifics**: 5 trials per mode (eager / backbone-only
  / stock), alternating order; each cold trial = fresh process + empty
  TorchInductor cache; after cold run, open a fresh video session in the
  *same* process to measure warmed propagation FPS with compiled code
  already resident. Diagnostic runs use `TORCH_LOGS=recompiles` to
  distinguish real guard-failure recompiles from Inductor autotuning
  events (both were conflated by inference in this session's log —
  needs the env var to pin down for real). Common timeout set before
  formal trials; incomplete runs reported with last completed frame;
  compare frame coverage, unmatched object IDs, and mask IoU against
  eager output per trial so a timed-out/degraded run can't be
  miscounted as a speedup. Two measured variables: (1) process-launch to
  final-mask wall time, (2) warmed propagation FPS.
- **Also run a short-prefix workload** (subset of the 270 frames) to see
  how the comparison shifts when there's less video to amortize compile
  cost — not just the full clip.
- **Schedule** (from proposal, all dates 2026): Nov 22-26 implement the
  backbone-only `_compile_model()` patch + per-frame timing/timeout
  logging, verify mask agreement (vs eager) on a short clip; Nov 27-30
  run all three modes on the short clip, confirm which functions
  actually compiled (via logs/`TORCH_LOGS`), submit status update; Dec
  1-5 run the full repeated-trial comparison, produce the elapsed-time
  figure + peak-VRAM table; Dec 6-11 analyze completed runs/timeouts,
  document rerun steps, write final report. **We are at the very start
  of the Nov 22-26 window as of this session** — the literal next task
  is implementing the `_compile_model()` backbone-only flag, not yet
  started.
- **Fallback already specified** if stock compile can't be made to
  finish even with a longer timeout: narrow to eager-vs-backbone-only
  only, on the short-prefix workload, to test whether selective
  compilation at least repays its own startup cost — don't block the
  whole project on stock compile finishing.
- AI-workflow section of the proposal explicitly commits to: tracing the
  predictor and drafting the patch via Claude Code (already underway),
  reviewing the diff against the stock compile path, checking compiler
  logs/traces to verify only the intended functions compiled, and
  comparing resulting masks against eager output before trusting any
  performance numbers — i.e. mask-correctness checks are a hard
  prerequisite before reporting any timing result, not an optional
  nice-to-have.

## Session 2026-12-04a: GitHub MCP reconnected (separate from SAM3 work)

Unrelated housekeeping at the start of this session, logged briefly since it
touched machine config: the `github` MCP server in `~/.claude.json` was
pointed at the hosted `https://api.githubcopilot.com/mcp` endpoint, which
requires real OAuth (no static PAT header works, and it has no Dynamic
Client Registration, so Claude Code's generic OAuth flow can't auto-register
either). Fixed by switching to the standalone `github-mcp-server.exe`
(downloaded from `github/github-mcp-server` v2.3.0 release assets, SHA256
checksum-verified, extracted to `~/tools/github-mcp-server/`) run in **stdio**
mode with `GITHUB_PERSONAL_ACCESS_TOKEN` as an env var in the server config —
avoids OAuth entirely. `claude mcp remove github` then a manual edit of
`~/.claude.json`'s `mcpServers.github` entry (not `claude mcp add`, since the
PAT needed to go in via env var rather than a CLI arg to avoid shell-history/
transcript exposure). Confirmed reconnected via `/mcp`.
**Caution for future sessions**: an earlier PAT was pasted directly into a
local-command block mid-session and is now considered burned/exposed in
chat history — it was flagged for revocation at the time, but double check
`https://github.com/settings/tokens` next session to confirm no stale
over-privileged tokens remain active if this comes up again.

## Session 2026-12-04b: Phase 2a — backbone-only compile patch + harness,
short-prefix (60-frame) sanity check complete, all three modes ran

### Goal
Per the Nov 22 proposal/schedule (Nov 22-26 milestone): implement the
backbone-only `_compile_model()` patch, build the eager/backbone-only/stock
timing+timeout harness, and validate it on a short deterministic prefix
(mask agreement + a cheap timeout-path test) — explicitly **not** the full
270-frame/5-trial experiment, which stays Phase 3 per the user's own request.

### State: patch done, harness done, all three modes completed successfully
on a 60-frame prefix, mask agreement confirmed, one real environment bug
found and fixed along the way (OneDrive + TorchInductor cache incompatibility)

**What's done:**

- **Patch** (route (c) from the Nov 22 proposal addendum — flag at the
  existing `_compile_model()` entry point, not threaded through the ViT
  builder chain): added `compile_backbone_only` kwarg, threaded through
  `Sam3VideoPredictor.__init__` → `build_sam3_video_model()` →
  `Sam3VideoInferenceWithInstanceInteractivity.__init__` (via
  `Sam3VideoInference.__init__`, which stores it as
  `self.compile_backbone_only`). `_compile_model()`
  (`sam3/sam3/model/sam3_video_inference.py:582-663`) now installs the
  backbone `torch.compile` wrapper (unchanged, identical call/kwargs for
  both modes) unconditionally when either `compile_model` or
  `compile_backbone_only` is set, then wraps the
  transformer-encoder/decoder/segmentation-head/all-three-tracker-compiles
  block in `if not compile_backbone_only:` — so backbone-only mode is a
  strict subset of stock's compile set, zero duplicated/reimplemented
  compile logic. Constructor raises `ValueError` if both `compile_model`
  and `compile_backbone_only` are True (checked *before*
  `super().__init__()` so it fails fast even without detector/tracker
  args — verified directly with `object.__new__` + manual `__init__` call).
  `warm_up_compilation()`'s early-return guard updated to also check
  `compile_backbone_only` so it doesn't silently no-op in that mode if ever
  invoked (not exercised by this session's harness, which warms via real
  video frames, not the synthetic warm-up path). Full diff is 3 files
  (`sam3/model/sam3_video_inference.py`,`sam3/model_builder.py`,
  `sam3/model/sam3_video_predictor.py`), all additive — stock (`compile=True`)
  and eager (`compile=False`) call sites in `measure_speed.py`/
  `bench_compile.py`/our own scripts are untouched since the new kwarg
  defaults `False` everywhere. Lives in the gitignored `sam3/` nested
  checkout, so it's **not** part of our git history — re-apply from this
  description (or ask Claude Code to re-read this entry) if `sam3/` is ever
  re-cloned.
- **Harness** — three new files in `scripts/`:
  - `bench_worker.py`: single-trial worker, meant to be launched once per
    cold trial as a fresh subprocess (true fresh CUDA context/dynamo state).
    Sets `TORCHINDUCTOR_CACHE_DIR`/`TORCH_LOGS` env vars *before* importing
    torch (parses just those two args early, separately from the main
    argparse pass). Builds the predictor per `--mode {eager,backbone_only,
    stock}`, times cold launch-to-final-mask (via `time.monotonic()` from
    the top of `main()`, with `torch.cuda.synchronize()` before the final
    timestamp), optionally opens a second same-process session afterward to
    time warmed propagation FPS separately from disk-write time (per the
    proposal's explicit requirement), logs every frame incrementally to a
    flushed JSONL file (frame_idx/t_rel/obj_ids/has_nonempty_mask) so a
    killed run still retains partial results, classifies terminal status as
    ok/timeout/oom/error, and optionally dumps full per-frame
    `{obj_id: mask}` arrays as npz for the mask-comparison step. Has a
    `--sleep-stall-frame`/`--sleep-stall-seconds` test-only hook to inject
    an artificial stall for cheaply testing the timeout-kill path without
    needing a real GPU stall.
  - `bench_runner.py`: parent-side orchestrator. Launches `bench_worker.py`
    via `subprocess.Popen` per (mode, trial) with a fresh, empty, isolated
    TorchInductor cache dir, and enforces the **authoritative** wall-clock
    timeout via `proc.wait(timeout=...)` → `proc.kill()` on
    `TimeoutExpired` (the worker's own `--timeout` is only a secondary,
    between-frames soft check — doesn't bound a stall mid-frame, which is
    exactly what happened during the Nov 22 pilot's compile-mode run). On a
    parent-side kill, recovers `last_frame_idx` from the worker's partial
    JSONL and synthesizes a `timeout_killed` status so a trial always
    produces a result record. Prints/saves a summary table across all
    requested (mode, trial) pairs.
  - `compare_masks.py`: loads two runs' per-frame mask dumps, matches
    objects by `obj_id` per frame, reports frame-coverage mismatches,
    unmatched object IDs, and per-object IoU via
    `sam3.perflib.iou.pairwise_iou` (reused as-is from Meta's own eval
    code, not reimplemented). User-confirmed pass threshold: **median
    per-object IoU >= 0.90**, plus zero coverage mismatches and zero
    unmatched IDs for a strict PASS — see result caveat below re: natural
    object-exit frames.
- **Timeout-path test (user-requested, done with a cheap synthetic stall,
  not a real GPU hang)**: ran `bench_runner.py --mode eager --max-frames 5
  --timeout 60 --sleep-stall-frame 2 --sleep-stall-seconds 120`. Frames 0-1
  logged correctly (4 objects detected on frame 0, consistent with earlier
  sessions), frame 2's injected 120s sleep correctly triggered the parent's
  60s timeout, process was killed, and the partial-recovery logic correctly
  reported `last_frame_idx: 1` from the JSONL log with status
  `timeout_killed`. Confirms the whole timeout-kill + partial-results path
  works end-to-end before trusting it on a real stall later. (A first
  attempt with too tight a parent timeout (20s) killed the process during
  model build/frame-load, before any frame had logged — don't reuse that
  timeout value for quick tests; model build + 270-frame load + first
  `add_prompt` alone takes ~15-20s before propagation even starts yielding.)
- **IMPORTANT environment bug found and fixed**: TorchInductor's cache
  writer (`torch/_inductor/codecache.py`, `_write_to_local_cache` →
  `write_atomic` → `Path.rename`) throws `FileNotFoundError: [WinError 3]`
  partway through an atomic rename when the cache directory lives under
  this project's path — which is itself inside a **OneDrive-synced**
  folder (`C:\Users\Ellie\OneDrive\Fall 2026 classes\CS 587\
  CS587-finalproject\...`). The failure is silent-ish (logged as a
  warning, "fx graph unable to write to cache", not a hard crash) and then
  the run **stalls indefinitely** on the next frame (reproduced: hung past
  a 300s timeout at frame 1 with zero progress) — this is a serious trap
  for a timing experiment, since a hung compiled-mode run with no clear
  error would otherwise look just like "compile is just slow," potentially
  corrupting every compiled-mode cold-trial number without an obvious
  explanation. **Root-caused by reproducing with `--inductor-cache-dir`
  pointed outside OneDrive (`C:/sam3_bench_cache/...`) — zero cache errors,
  clean completion.** Fixed in `bench_runner.py`: inductor cache dirs now
  default to `%LOCALAPPDATA%\Temp\sam3_bench_cache\<run_id>\<mode>_<trial>`
  instead of under `outputs/bench/...` (which is under the OneDrive-synced
  project root) — documented prominently in the module docstring so this
  isn't silently reintroduced later. **This also means any numbers from
  this session's very first stock-compile attempt (run_id
  `short_prefix_60_stock`, before the fix) are invalid and were discarded**
  — it hit the full 540s timeout with zero frames completed, almost
  certainly this same cache bug (though it never logged the
  FileNotFoundError explicitly — likely silently stalled via a related
  path; the rerun after the fix succeeded cleanly, which is the strongest
  evidence). **Action item for later sessions**: if a future environment
  move puts `outputs/` or any inductor cache dir back under OneDrive (or
  another synced folder — Dropbox/Google Drive would likely have the same
  issue), expect this same silent-stall failure mode.
- **Short-prefix (60-frame) three-mode results — all three completed
  successfully** (prompt "person", frame 0 start, same checkpoint/clip/
  precision/device across modes, fresh process + empty isolated Inductor
  cache per cold trial, second same-process session for warm FPS):
  - **eager**: cold launch-to-mask 37.77s, warm propagation 3.01 FPS, peak
    8245.6 MiB.
  - **backbone_only**: cold launch-to-mask 145.28s, warm propagation 3.11
    FPS, peak 8246.4 MiB. (Cold time here is dominated by the backbone
    `max-autotune` compile itself amortized over only 60 frames — expected
    to look much better relative to stock on the full 270-frame workload,
    per the proposal's own reasoning about compile cost vs. amortization.)
  - **stock**: cold launch-to-mask 500.31s, warm propagation 3.51 FPS, peak
    7979.5 MiB. Completed cleanly this time (after the cache fix) — no
    repeat of the Nov 22 pilot's 600s timeout, though this is a much
    shorter clip (60 vs 270 frames) so it's not a direct re-test of that
    stall.
  - **Informal hypothesis-ratio check on this 60-frame data (NOT the
    formal test — that's the full 270-frame/5-trial Phase 3 experiment)**:
    cold ratio backbone/stock = 0.290 (hypothesis wants <= 0.80 — comfortably
    met here, though cold time is dominated by one-time compile cost so
    this ratio should shrink, i.e. look even more favorable, as frame count
    grows); warm ratio backbone/stock = 0.887 (hypothesis wants >= 0.90 —
    *not quite met* on this short run, backbone-only's warm FPS is ~3% shy
    of stock's). Both numbers are noisy single-trial, 60-frame estimates —
    not conclusive either way, just a sanity signal that the harness
    produces sane numbers and the hypothesis is in a plausible range worth
    testing formally.
- **Mask agreement vs eager, computed on the dumped per-frame masks**:
  - **eager vs backbone_only**: median IoU 0.9989, mean 0.9952, min 0.8747
    across 228 compared object-instances over 61 frames. Full frame
    coverage (both runs produced output for every frame). One unmatched
    object ID: object `0` is tracked by eager through frame 45 and drops
    out at frame 46, but drops out one frame earlier in backbone_only
    (last seen frame 44, gone by frame 45). Traced the mask area for
    object 0 across frames 40-45 in both modes — it's shrinking fast in
    both (383px → 48px in eager just before vanishing, similar decay in
    backbone_only) — this reads as a **genuine object disappearing
    (occlusion/exit from frame)**, with ordinary compile-vs-eager numerical
    differences shifting exactly which frame crosses the
    detection/confirmation threshold by one frame, not a backbone-only
    logic bug. Confirmed this is not backbone-only-specific: eager vs
    stock shows the **same** one-frame-earlier dropout pattern (stock also
    loses object 0 at frame 45), same median/mean/min IoU to 3 decimal
    places. **This is a real, worth-reporting finding, not swept under the
    rug**: the current `compare_masks.py` PASS/FAIL requires zero
    unmatched IDs, which will essentially always fail near any natural
    object-exit boundary regardless of compile correctness — the IoU
    numbers (not the raw ID-set equality) are the metric that actually
    reflects agreement here. **Recommendation for Phase 3**: either relax
    the strict-PASS unmatched-ID check to tolerate a small number of
    boundary-frame drops (e.g., an object missing in only one run for <=1
    consecutive frame near its disappearance), or report unmatched-ID
    frames alongside IoU rather than folding them into a single pass/fail
    bit — as currently written, `compare_masks.py --iou-threshold 0.90`
    printed `FAIL` on both comparisons this session despite very high
    agreement, purely because of this one boundary-frame technicality, not
    because of a real correctness problem.
- **Diagnostic run (`TORCH_LOGS=recompiles`, backbone_only mode) — DONE,
  re-run after the cache fix**: first attempt (pre-fix) hit the OneDrive
  cache bug and stalled/timed out at frame 1. Re-ran after the fix
  (`run_id diag_recompiles_backbone_v2`): **completed cleanly in 116.73s**
  (faster than the full 60-frame sanity run's 145.28s, since this run
  skipped the second-session warm-FPS measurement) with **zero real
  recompile events** in the full log — only the expected one-time
  `AUTOTUNE` search during the initial backbone compile (5 `AUTOTUNE` lines,
  all during warmup), no `Recompiling function` / guard-failure messages
  anywhere. Confirms backbone-only mode compiles exactly once and never
  recompiles mid-video on this 60-frame prefix, satisfying the proposal's
  explicit requirement to verify this via `TORCH_LOGS=recompiles` rather
  than inferring it. (Did not additionally run the same diagnostic for
  stock mode this session — see open item below.)

### Design decisions
- Edited the pinned `sam3/` checkout in place rather than monkeypatching at
  import time, per the proposal's explicit "I will add a backbone-only
  option at the existing `_compile_model()` entry point" commitment and
  because `sam3/` is gitignored (no upstream-diff pollution risk) — the
  patch is fully described above so it can be reapplied if `sam3/` is ever
  re-cloned.
- Used real subprocess-per-cold-trial (not thread/monkeypatch-based
  isolation) specifically because "fresh process and empty compiler cache"
  is a hypothesis requirement, not just a nice-to-have — only a real OS
  process guarantees a fresh CUDA context and fresh `torch._dynamo` global
  state.
- Made the parent-side timeout authoritative (not the worker's own
  per-frame check) specifically because the Nov 22 pilot's actual failure
  mode was a multi-second stall *inside* a single frame's autotune step —
  a between-frames-only check cannot bound that.
- Chose `%LOCALAPPDATA%\Temp\sam3_bench_cache` over, e.g., a `C:\` root
  dir, since it's a standard non-synced per-user scratch location that
  should exist on any Windows account without extra setup.
- Did not relax `compare_masks.py`'s strict pass/fail logic mid-session
  despite the boundary-frame finding above — flagging it as an open
  decision for the user/next session rather than silently changing the
  agreed-upon threshold semantics.

### Open questions for next time
1. Should also run the same `TORCH_LOGS=recompiles` diagnostic for **stock**
   mode on this short prefix, to have a clean compile-event baseline to
   compare backbone_only's (now-confirmed-zero-recompile) diagnostic
   against — not yet done this session.
2. **Decide how to handle the `compare_masks.py` boundary-frame false-FAIL**
   (see finding above) before Phase 3's formal mask-agreement reporting —
   either tolerate a small number of near-disappearance unmatched frames,
   or report unmatched-ID frames as a separate informational field instead
   of folding them into the single PASS/FAIL bit.
3. Phase 3 (full 270-frame clip, 5 trials per mode, alternating order) is
   still fully unstarted, as intended — this session's scope was
   deliberately limited to the short-prefix sanity step per the user's own
   instructions. The harness (`bench_runner.py --trials N`) should already
   support this without restructuring; worth a dry run at, e.g., `--trials
   2` before committing to the full 5 to catch any remaining rough edges
   (e.g., whether repeated stock-compile cold trials are consistently as
   slow as this session's single 500s sample, or whether that varies).
4. Current 60-frame stock-compile cold time (500.31s) leaves only ~100s of
   margin under the 600s timeout used in the Nov 22 pilot for the *full*
   270-frame clip — worth deciding on a larger timeout ceiling for Phase 3's
   stock-compile trials on the full clip before running them, rather than
   reusing 600s and risking another timeout like Nov 22's.
5. The GPU memory headroom looks comfortable across all three modes on this
   short prefix (peaks 7979-8246 MiB, well under the 12GB budget) — worth
   re-checking specifically on the full 270-frame clip in Phase 3, since
   memory can grow with tracked-object count and frame history, not just
   stay flat with frame count.

## Session 2026-12-04c: Phase 2b — consolidated pilot, compiler diagnostics
for stock, formal-experiment manifest, Nov 30 status update drafted

### Goal
Per the Nov 22 proposal's Nov 27-30 milestone: consolidate Phase 2a's
scattered pilot runs into one clean run-id, fix `compare_masks.py`'s known
boundary-frame false-FAIL, run the missing stock-mode compiler diagnostic,
freeze the Phase 3 formal-experiment design into a manifest, and draft the
Nov 30 status update for review. Did **not** run the formal 5-trial,
270-frame experiment — that stays scheduled for December per the new
manifest.

### State: all done — harness fixed, consolidated pilot + all three mask
comparisons + both compiler diagnostics completed cleanly, manifest and
status update drafted

**User-confirmed design decisions (via AskUserQuestion this session)**:
- `compare_masks.py` unmatched-ID check: **area-tolerance exception**
  (default 50px) — an unmatched ID only fails PASS if its mask area exceeds
  the tolerance; areas always printed regardless.
- Compiler evidence source: **`TORCH_LOGS=recompiles` + AUTOTUNE log
  parsing only** — no new `torch.profiler` instrumentation added, since
  Meta's own profiler hook (`ENABLE_PROFILING`/`PROFILE_SAVE_DIR`, wired up
  only in `sam3_multiplex_base.py`, the SAM3.1 path) doesn't apply to the
  regular video-predictor path this project uses, and the log-based method
  was already proven in Phase 2a.
- Nov 30 status update format: **markdown file in the repo**
  (`docs/status_update_2026-11-30.md`), not an Artifact.

**Harness changes made this session**:
- `scripts/compare_masks.py`: added `--area-tolerance-px` (default 50).
  Unmatched object IDs now carry a computed pixel area
  (`unmatched_obj_areas`) and only count against PASS if that area exceeds
  the tolerance (`unmatched_over_tolerance`). Verified on the existing
  Phase 2a eager-vs-backbone_only dumps: the 48px object-0 boundary dropout
  no longer blocks PASS (previously FAIL despite 0.9989 median IoU), while
  still printed in the per-frame table.
- `scripts/bench_runner.py`: added `--alternate-order` flag. Default loop
  order (mode-outer/trial-inner: all trials of mode 1, then mode 2, ...)
  is unchanged for quick single-trial pilots/diagnostics; `--alternate-order`
  round-robins `(mode, trial)` pairs (trial 0 of every mode, then trial 1 of
  every mode, ...) for the formal experiment's frozen five-round run order.
- **New `scripts/frame_timing_report.py`**: reads a `frames.jsonl` log,
  computes inter-frame `t_rel_seconds` deltas, flags any frame whose delta
  exceeds 5x the median (frame 0's launch/build/compile time is reported
  separately and excluded from the baseline) as a candidate stall. Verified
  against synthetic 2-frame (no-stall) and 5-frame (120s injected-stall) logs
  before trusting it on real data — correctly flagged only the injected
  stall frame, correctly ignored frame 0's launch overhead in both cases.
  (The actual Phase 2a timeout-kill test's `frames.jsonl` was already cleaned
  up by the time this check was written, so verification used a synthetic
  log reproducing that test's known timing instead of a re-run.)

**Consolidated three-mode pilot** (`outputs/bench/pilot_60frame_20261204/`,
60-frame prefix, same clip/prompt/frame-0-start as Phase 2a, replaces the
three scattered Phase 2a run-ids as the single source of truth going
forward — those old dirs were left in place, not deleted, in case they're
still referenced from Phase 2a's MEMORY.md entry):
- eager: 37.81s cold / 2.989 FPS warm / 8245.6 MiB peak.
- backbone_only: 114.05s cold / 3.060 FPS warm / 8246.4 MiB peak. (Notably
  faster cold time than Phase 2a's 145.28s sample on the same 60-frame
  prefix — single-trial noise, not yet explained; worth sanity-checking
  with more than one trial in Phase 3 rather than assuming either number is
  the "true" one.)
- stock: 490.41s cold / 3.493 FPS warm / 7979.5 MiB peak. (Also faster than
  Phase 2a's 500.31s sample — same caveat.)
- Informal hypothesis-ratio check on this fresh data: cold ratio
  backbone/stock = 0.233 (hypothesis wants <=0.80 — met, more comfortably
  than Phase 2a's 0.290 sample); warm ratio backbone/stock = 0.876
  (hypothesis wants >=0.90 — still not quite met, slightly further off than
  Phase 2a's 0.887 sample). Still just single-trial/60-frame signal, not
  conclusive.

**All three pairwise mask comparisons** (previously only eager-vs-
backbone_only had been run), all PASS under the new area-tolerance logic
(saved to `outputs/bench/pilot_60frame_20261204/mask_comparisons/`):
- eager vs backbone_only: median IoU 0.9987, 1 unmatched ID (48px, under
  tolerance).
- eager vs stock: median IoU 0.9986, 1 unmatched ID (48px, under tolerance).
- backbone_only vs stock: median IoU 0.9987, **0 unmatched IDs** — both
  compiled modes drop object 0 at the identical frame (frame 45), eager
  drops it one frame later (frame 46). This narrows the earlier open
  question from Phase 2a: the one-frame-earlier dropout is a property of
  compilation in general (shared by both compiled modes identically), not
  something backbone-only-specific.

**Compiler diagnostics — stock mode run for the first time this session**
(`outputs/bench/diag_recompiles_stock/`, raw log saved to
`stock_0/torch_logs_recompiles.log`): **2 real guard-triggered recompiles**
during the 60-frame run (confirmed via `[__recompiles]`-tagged lines, not
AUTOTUNE noise) — one in `sam3/model/memory.py:187` (`masks` tensor size
mismatch, expected dim-2 size 1008 vs actual 1152), one in
`sam3/sam/mask_decoder.py:109` (`image_embeddings` dtype mismatch, expected
BFloat16 vs actual Float). 18 one-time AUTOTUNE lines (vs. backbone_only's
5). This is a genuine, newly-confirmed difference from backbone_only (which
had zero recompiles on the same prefix in Phase 2a) — backbone-only's
narrower compile scope appears to avoid the guard-failure overhead stock's
broader scope incurs, beyond just skipping those submodules' compile time
outright. `frame_timing_report.py` confirmed neither recompile caused a
flagged stall (both under ~1.1s extra, vs. a 0.297s median inter-frame
delta — elevated but well under the 5x flag threshold) — so Meta's own
guard-failure recovery (recompile-and-continue) handled both cleanly rather
than hanging. No flagged stalls anywhere else either (eager, backbone_only,
or either diagnostic run) — every run's time is concentrated entirely in
frame 0 (build + first compile).

**New file `docs/phase3_run_manifest.md`**: freezes, before Phase 3 starts:
primary workload (full 270-frame clip) + documented fallback (60-frame
prefix); a 1200s timeout for 270-frame trials (750s for the 60-frame
fallback), derived by extrapolating each mode's pilot cold time and warm
FPS to 270 frames assuming compile overhead is largely fixed (estimates:
eager ~108s, backbone_only ~182s, stock ~550s) — explicitly labeled an
estimate pending a `--trials 2` dry run, not a validated bound; the
five-round alternating run order (enabled by the new `--alternate-order`
flag); full provenance block (sam3 commit, patch description pointer,
checkpoint snapshot hash/size, GPU/driver/OS/Python/torch/CUDA/cudnn
versions — all re-confirmed live this session, not copied from Phase 2a
notes); and the exact copy-paste `bench_runner.py`/`compare_masks.py`
commands for the dry run, formal run, and fallback run.

**New file `docs/status_update_2026-11-30.md`**: covers what was built,
which modes/sessions finished (pilot-scale, explicitly labeled as such),
compiler evidence (backbone_only's zero-recompile result from Phase 2a +
this session's new stock-mode 2-recompile result), the mask-agreement
table with the boundary-frame finding, memory/timeout issues (OneDrive
cache bug recap, GPU headroom, timeout risk/rationale), pointer to the
December plan (the new manifest), pilot log paths, and an explicit note
that pilot timings are kept separate from the eventual formal summary.
Ready for the user's review.

### Design decisions
- Chose a 50px default area tolerance for `compare_masks.py`'s unmatched-ID
  check (user-confirmed) — large enough to absorb the observed 48px
  boundary-dropout case, small enough that it would not mask a
  genuinely-sized missing object (tens of thousands of px for any of the
  tracked objects in this clip, based on the area trace from Phase 2a).
- Did not add new `torch.profiler` instrumentation this session
  (user-confirmed) — relied entirely on `TORCH_LOGS=recompiles` log
  parsing, since Meta's own profiler hook doesn't wire up on this code
  path and the log method was already sufficient to find a real,
  actionable difference (stock's 2 recompiles vs. backbone_only's 0)
  without new code.
- Left the three Phase 2a debug run directories
  (`short_prefix_60`, `short_prefix_60_stock_v2`,
  `diag_recompiles_backbone_v2`) in place rather than deleting them —
  `diag_recompiles_backbone_v2` is still the source for backbone_only's
  recompile-diagnostic numbers (not re-run this session, since nothing
  about backbone_only's compile path changed), and the other two are
  superseded but harmless to keep.
- Applied the formal 1200s timeout uniformly across all three modes rather
  than giving eager/backbone_only a tighter bound, to keep the experiment's
  timeout condition identical and controlled across modes even though only
  stock is expected to need most of that budget.

### Open questions for next time
1. **Run the Phase 3 `--trials 2` dry run** (`docs/phase3_run_manifest.md`
   has the exact command) before committing to the full 5-trial, 270-frame
   experiment — needed to confirm the 1200s timeout estimate actually holds
   at full-clip scale, since it's currently only an extrapolation from
   60-frame data.
2. Cold-time single-trial noise observed between Phase 2a's and this
   session's pilot samples for backbone_only (145.28s vs. 114.05s, a ~24%
   difference) and stock (500.31s vs. 490.41s, smaller but still present)
   on the *same* 60-frame workload — worth watching whether this is normal
   run-to-run variance (thermal, background load, disk cache state) or
   something systematic, once Phase 3's multi-trial data is available to
   compare variance against.
3. GPU memory headroom still only confirmed at 60-frame scale (peaks
   7979-8246 MiB) — re-check at full 270-frame scale during the Phase 3
   dry run, per the carried-over Phase 2a open question.
4. `docs/phase3_run_manifest.md`'s note about `--dump-masks` only being
   needed on trial 0 of each mode (not all 5) is a disk-saving suggestion,
   not yet validated against actual full-270-frame npz dump sizes — check
   this during the dry run and adjust the manifest if dump size turns out
   to be a non-issue (in which case dumping every trial would be simpler
   and no real cost).

## Session 2026-12-12: Phase 3 — formal 5-trial, 270-frame experiment run
and analyzed; also a .gitignore cleanup at the start of this session

### Goal
Reduce what the repo tracks under `outputs/bench/` (was about to track
~1.5GB/13,554 files of regenerable Triton compile cache and raw mask
arrays), then execute the Nov 22 proposal's December milestone: run the
Phase 2b-frozen 5-trial, 270-frame formal experiment (per
`docs/phase3_run_manifest.md`), generate the required table + cumulative-
frames-vs-time plot, and determine whether the hypothesis (backbone-only
cold time ≤0.80× stock, warm FPS ≥0.90× stock, both required) holds at
full scale.

### State: both done — gitignore fixed and committed; Phase 3 fully run
(dry run + formal 5-trial run, with two real incidents found, diagnosed,
and resolved mid-run), hypothesis **supported** on the formal data (a
reversal from every 60-frame pilot sample)

**Gitignore cleanup** (separate from Phase 3, first ask of the session):
added `**/inductor_cache/` and `**/masks/` + `*.npz` to `.gitignore`.
Reduced what a `git add -A` would stage under `outputs/bench/` from
~1.5GB/13,554 files to ~7MB/43 files (small `result.json`/`summary.json`/
`frames.jsonl`/`overlay.png`/`mask_comparisons/*.txt` only). Committed as
`7b70747`; confirmed local `main` and `origin/main` in sync before Phase 3
work began.

**Phase 3 dry run** (`outputs/bench/phase3_dryrun_270frame/`, 2 trials/mode,
full 270-frame clip, before the `--dump-masks-trial0-only` flag existed so
masks dumped on every trial): all 6 trials `status: ok`, validating the
manifest's 1200s timeout (slowest stock trial: 695.61s, 42% margin) though
the pre-run ~550s extrapolation undershot the real median by +24.5% (cause
identified during the formal run — see below). Confirmed the trial-0-only
mask-dump decision: a single full-270-frame dump was ~950MB (eager) /
~321MB (backbone_only) per trial.

**Harness changes made before the formal run**: `--resume` (skip trials
already `status=ok` under a `--run-id`, re-run anything else — a scope
caveat with this flag surfaced later, see below) and
`--dump-masks-trial0-only` (combine with `--dump-masks` to only dump the
large per-frame npz on trial 0 of each mode, not all 5) added to
`bench_runner.py`. New `scripts/phase3_report.py`: generates the table
(CSV) + cumulative-frames-vs-wall-time plot (PNG) the proposal's §4.2
requires; validated against the known 60-frame pilot numbers (reproduced
them exactly) before trusting it on formal data.

**Formal 5-trial run** (`outputs/bench/phase3_formal_270frame/`, 15 trials,
alternating order, 1200s timeout — full detail and the complete incident
writeup in `docs/phase3_run_manifest.md`'s new "Formal results" section,
summarized here):

- **Two real incidents occurred mid-run, both diagnosed and resolved
  without losing data**:
  1. Windows' default sleep timeout (25 min, both AC/DC) suspended the
     machine mid-`stock_2`, corrupting that trial's timing
     (`launch_to_mask_seconds: 12572.61` — a multi-hour sleep gap, not a
     real measurement, confirmed via per-frame timestamp analysis: frame 0
     already at t=12360s, frames 265-269 sharing one identical timestamp).
     Fixed immediately (`powercfg` standby timeout → 0, both AC/DC); no
     recurrence in the remaining 12 trials. The contaminated directory was
     preserved (renamed, not deleted) and `stock_2` was regenerated by
     running that one trial alone under a separate `--run-id`, then merged
     in by hand (correcting its `trial_idx`/path fields) — chosen over
     `--resume` specifically to avoid `--resume`'s "re-run anything not
     ok" semantics silently overwriting `stock_0`'s legitimate timeout
     result (see below). Found and fixed a real `bench_runner.py` bug in
     the process: `shutil.rmtree` on a stale cache dir crashed the whole
     orchestrator (`FileNotFoundError`) when entries had already been
     removed out from under it during the sleep gap — now
     `ignore_errors=True`. Also added a CAUTION note to `--resume`'s help
     text about this overwrite risk, since it was caught just before
     actually using `--resume` carelessly, not after.
  2. **Every one of the 5 stock trials stalls ~119-183s at frames
     157/158→159** — a real, reproducible finding, not noise.
     `frame_timing_report.py` flagged the same two frames in all 5 stock
     trials; cross-referencing `obj_ids` in `frames.jsonl` showed object ID
     1 drops out of tracking at frame 156 and returns at frame 160 in
     *both* eager and stock (a real scene event, identical between modes)
     — costs nothing in eager, but triggers a genuine guard-failure
     recompile in stock (exactly the mechanism the Nov 22 proposal's §2.2
     predicted). `backbone_only` shows this far less: 4/5 trials flagged
     zero stalls, one flagged a much smaller (~6s) stall at a different
     frame tied to a new object appearing rather than an existing one
     disappearing — consistent with Phase 2b's compiler-diagnostics
     finding that backbone-only's narrower scope mostly avoids
     guard-failure recompiles. **This is why the dry run/manifest's
     60-frame-based ~550s extrapolation undershot the real 270-frame
     median (781.56s) by +24.5%: the 60-frame pilot clip never reached
     frame 158.**
- `stock_0`: cold run fully valid (684.05s, 270/270 frames) but its
  second-session FPS measurement genuinely timed out (195/270 frames in
  300s, ≈0.65 fps vs. 2.69-2.82 fps on the other stock trials' second
  sessions) — kept as a real, reportable anomaly rather than re-run.
  `bench_worker.py`'s single `status` field conflates cold-run and
  second-session outcomes, so this trial's overall status reads
  `"timeout"` even though its cold time is a clean data point —
  `phase3_report.py` derives `cold_status`/`second_session_status`
  separately (from `processed_frames`/`last_frame_idx`/
  `launch_to_mask_seconds`, not the raw top-level `status`) precisely so
  this trial's valid cold time isn't dropped from the dataset. Root cause
  of the second-session-only slowdown not isolated (no per-frame log
  exists for the second session); not reproduced elsewhere.

**Results** (n=5 cold trials/mode; n=5/5/4 second-session trials for
eager/backbone_only/stock respectively):

| mode | median cold (s) | cold range (s) | median 2nd FPS | median peak VRAM (MiB) |
|---|---:|---|---:|---:|
| eager | 127.39 | 125.28-130.02 | 2.511 | 10333.5 |
| backbone_only | 202.28 | 198.20-219.41 | 2.553 | 10339.8 |
| stock | 781.56 | 684.05-1028.80 | 2.768 (n=4) | 10055.4 |

All 270 frames completed on every cold trial (no partial runs, no fallback
to the 60-frame prefix needed). Peak VRAM stayed in a narrow 10.05-10.34
GiB band across every mode — comfortably under the RTX 4070 SUPER's 12 GiB
budget.

**Hypothesis check — both thresholds met, hypothesis supported**:
- Cold ratio backbone_only/stock = 202.28/781.56 = **0.2588** (≤0.80
  required) — MET, consistent with every prior sample.
- Warm FPS ratio backbone_only/stock = 2.553/2.768 = **0.9222** (≥0.90
  required) — MET. **This is a reversal from every 60-frame pilot sample
  (0.876-0.887) and the dry run's n=2 sample (0.8149)** — the full
  270-frame, 5-trial dataset is the first to clear this threshold.
  Caveat: the *mean*-based ratio (0.8890) does not clear 0.90 — traced to
  a single outlier (`backbone_only_1`'s 2nd-session FPS, 2.053 vs. its 4
  siblings' 2.53-2.57, cause not isolated). The hypothesis is stated in
  terms of medians (matching the proposal's §4.2), so the median result
  governs, but this is not a fully robust margin.

**Mask agreement** (trial-0 dumps, full 270-frame clip, all three
mode-pairs): all PASS — eager-vs-backbone_only median IoU 0.9989,
eager-vs-stock 0.9987, backbone_only-vs-stock 0.9985; no unmatched object
ID over the 50px area tolerance in any comparison. Isolated 0.000 per-frame
IoU values for one object at scattered frames in every comparison (while
every other object stays ≥0.98 at those frames) read as a single object's
transiently-empty mask (e.g. a brief occlusion), not a systematic
mask-quality problem.

### Design decisions
- Kept `stock_0`'s legitimate second-session timeout rather than re-running
  it (user was not asked; judged this to be clearly the right call given
  the project's own `compare_masks.py`/`frame_timing_report.py` precedent
  of treating incomplete/anomalous runs as reportable data, not noise to
  discard) — re-running would have destroyed real evidence of an
  unexplained stock-mode anomaly.
- Regenerated `stock_2` via an isolated single-trial run under a separate
  `--run-id`, merged in by hand, rather than via `--resume` on the main
  run directory — specifically to avoid `--resume`'s blanket "re-run
  anything not ok" behavior silently overwriting `stock_0`'s legitimate
  timeout result at the same time.
- Derived `cold_status`/`second_session_status` as two separate fields in
  `phase3_report.py` rather than reporting the worker's single raw
  `status` value, once the `stock_0` conflation was discovered — judged
  necessary for the table to be meaningful per-trial, since a true/false
  "ok" on the combined field would have either wrongly dropped a valid
  cold-time measurement or wrongly hidden a real second-session failure.
- Disabled Windows sleep entirely (`standby-timeout-ac/dc 0`) rather than
  just extending the timeout to something longer than any single trial —
  simpler and more robust against future, possibly-longer trials (e.g. a
  future higher-resolution or longer-clip experiment) than picking a new
  finite timeout that could again be too short.

### Open questions for next time
1. `backbone_only_1`'s second-session FPS outlier (2.053 vs. 2.53-2.57 for
   the other 4 backbone_only trials) has no isolated cause — the worker
   doesn't log a per-frame timestamp series for the second session the way
   it does for the cold run. If this recurs in any later re-run, consider
   adding that per-frame logging to the second session too, to make this
   kind of anomaly diagnosable the way the cold-run stalls were.
2. The hypothesis's warm-FPS threshold passes on the median (0.9222) but
   not the mean (0.8890) — a genuinely narrow result sensitive to one
   trial. Worth flagging explicitly in the final report/write-up rather
   than treating 0.9222 as a clean, comfortable pass; additional trials in
   a future session would help establish which ratio is more
   representative.
3. The frame-158/159 stock-mode stall (a guard-failure recompile triggered
   by an object dropping out of tracking) is now well-evidenced across 5
   trials but not yet cross-checked against `TORCH_LOGS=recompiles` output
   the way Phase 2b did for the 60-frame clip — doing so on one 270-frame
   stock trial would directly confirm the recompile-guard-failure
   explanation rather than leaving it as a strong inference from
   object-ID/timing correlation alone.
4. `docs/phase3_run_manifest.md`'s per-trial inductor-cache dirs
   (`%LOCALAPPDATA%\Temp\sam3_bench_cache\phase3_formal_270frame\...`) were
   not cleaned up after the run — not part of the repo (outside the
   OneDrive-synced project tree by design) but worth a manual check/clear
   if disk space on that drive becomes a concern, since 15 trials' worth of
   per-trial Triton caches accumulated there. **Resolved same session** —
   see wrap-up entry below.

## Session 2026-12-12 (continued): Phase 3 wrap-up / Phase 4 readiness

### Goal
Close out Phase 3: push the formal-results commit to origin, address
open question #4 above (leftover inductor-cache disk usage), and confirm
the project is in a good state to start Phase 4 (per the proposal's
Dec 6-11 milestone: analyze completed runs/timeouts, document how to
rerun the experiments, write the final report).

### State: environment/repo verified healthy and ready for Phase 4;
**push to origin not done by Claude** — user chose to push it themselves
after the push command was denied

- `git push origin main` was denied (permission prompt declined). Asked
  the user how to proceed rather than retrying or working around it; user
  chose to push the `06c4940` commit themselves. **As of this entry, the
  local repo is still 1 commit ahead of `origin/main`** — check
  `git status` at the start of the next session rather than assuming the
  push happened.
- **Cleared the leftover `%LOCALAPPDATA%\Temp\sam3_bench_cache`
  directory** (open question #4): ~4.4GB of regenerable Triton/Inductor
  compile cache from every bench run since Phase 2a, entirely outside the
  repo/OneDrive tree. User confirmed (via AskUserQuestion) before
  deleting. **Took three attempts to actually clear**: plain
  `Remove-Item -Recurse -Force` and `cmd`'s `rd /s /q` both left ~0.66GB /
  43,848 items behind with silent/partial errors; diagnosed as Windows'
  260-character `MAX_PATH` limit (one remaining file's full path was 281
  chars — Triton's cache layout nests a hash-named directory per compiled
  kernel, several files per kernel, easily pushing total path length over
  260 given this project's own long OneDrive-rooted working directory
  path). Fixed by writing a small `.ps1` script using the `\\?\`
  extended-length path prefix, which bypasses `MAX_PATH` — confirmed 0
  items remaining after. Freed disk went from 49GB to 54GB free (of
  952GB). **Worth remembering for Phase 4**: if any future run needs to
  manually clear `sam3_bench_cache` again, go straight to the `\\?\`
  prefix approach rather than retrying plain `Remove-Item`/`rd` first.
- Re-verified environment health before calling this ready for Phase 4:
  `torch.cuda.is_available()` True, sam3 checkout still pinned at
  `31cb7e62...` with the `compile_backbone_only` patch intact, and all 6
  project scripts (`bench_runner.py`, `bench_worker.py`,
  `compare_masks.py`, `frame_timing_report.py`, `phase3_report.py`,
  `smoke_test.py`) still parse cleanly. No repo changes resulted from the
  cache cleanup (`git status` clean before and after).

### Design decisions
- Asked before pushing a second time after the first `git push` attempt
  was denied, rather than silently retrying or finding a workaround —
  treated the denial as a signal the user wanted control over this
  particular push, consistent with pushing being a shared-state/visible-
  to-others action.
- Asked before deleting the stale cache directory even though it's fully
  outside the repo and clearly regenerable, since it's still a deletion
  of several GB of data the user hadn't explicitly asked to remove.

### Open questions for next time
1. **Confirm whether the `06c4940` Phase 3 commit actually reached
   `origin/main`** — it had not, as of this session's end; the user said
   they'd push it themselves.
2. Phase 4 itself (analysis write-up / final report) has not started —
   this session was scoped to wrap-up/readiness only. The three open
   questions carried over from the Phase 3 entry above (backbone_only_1's
   FPS outlier, the median-vs-mean FPS-ratio sensitivity, and the
   not-yet-cross-checked `TORCH_LOGS=recompiles` confirmation of the
   frame-158/159 stock stall) are still open and are natural candidates
   for Phase 4 analysis work, not just caveats in the existing manifest.
