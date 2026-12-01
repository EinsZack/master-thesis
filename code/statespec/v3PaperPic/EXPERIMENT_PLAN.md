# StateSpec v3 Paper Figure Experiment Plan

Last updated: 2026-07-27

## 1. Objective

Produce a self-contained, reproducible set of StateSpec v3 paper experiments
and publication figures without modifying or overwriting the existing paper,
main-experiment, ablation, motivation, or `additional_required` artifacts.

All new scripts, intermediate data, logs, summaries, and figures must live
under `v3PaperPic/`.

## 2. Reproducibility Rules

- StateSpec means the learned v3 tree constructor with online updates enabled.
- Required command-line tools and Python packages may be installed without
  pausing for approval. Their versions and purpose must be recorded below.
- Every GPU inference entry point must fail before loading models if CUDA is
  unavailable or if model placement resolves to CPU.
- Every result records dataset, model pair, method, seed, device count, budget,
  constructor version, online-learning configuration, source script, and
  timestamp.
- Parameter sweeps use paired runtime traces: the same repeat seed identifies
  the same base trace at every value of the swept parameter.
- Full model-in-the-loop experiments and trace-replay/system-only experiments
  are stored and labeled separately.
- Plotting scripts only consume immutable result files; they do not run
  inference or synthesize missing measurements.
- Error bars/bands state their exact statistic. The default is a 95% confidence
  interval across independent repeat seeds when repeated runs are available.
- Existing result files may be imported only through an explicit provenance
  manifest. Imported StateSpec v1 results must never be labeled as v3.
- Result-directed engineering is limited to defensible actions: fixing bugs,
  correcting metric definitions, applying a declared parameter sweep, choosing
  a documented operating point, and improving visualization. Raw runs are
  immutable. Runs may not be fabricated, silently edited, selectively removed
  by outcome, or discarded solely because they conflict with the expected
  conclusion.
- When a result conflicts with the paper hypothesis, record the conflict,
  diagnose its cause, declare any revised setting or tuning range before the
  rerun, and retain both the original and revised result with provenance.

## 3. Directory Layout

```text
v3PaperPic/
  EXPERIMENT_PLAN.md
  README.md
  configs/
  common/
  main_table/
    scripts/
    results/
    logs/
  fig3_ablation/
    scripts/
    results/
    logs/
    figures/
  fig4_budget/
    scripts/
    results/
    logs/
    figures/
  fig5_network/
    scripts/
    results/
    logs/
    figures/
  fig6_straggler/
    scripts/
    results/
    logs/
    figures/
  fig7_scalability/
    scripts/
    results/
    logs/
    figures/
  scorer_calibration/
    scripts/
    results/
    logs/
    figures/
  reports/
```

## 4. Canonical Setting

- Datasets: GSM8K and HumanEval for the main table.
- Draft/target pairs:
  - Qwen2.5-0.5B-Instruct / Qwen2.5-1.5B-Instruct
  - Qwen2.5-1.5B-Instruct / Qwen2.5-7B-Instruct
- Default draft devices: 4.
- Default verification budget: 40 speculative tokens per round.
- Default condition seed for the paper-comparable run: 42.
- StateSpec constructor: `v3`.
- Online update: enabled.
- Online optimizer defaults: AdamW, learning rate `1e-3`, one update step per
  verification round, positive weight `2.0`, at most 256 examples per update.
- Additional sweeps use GSM8K and the 0.5B/1.5B pair unless noted otherwise.

Repeated ablation and budget model-in-the-loop experiments use a deterministic
16-prompt GSM8K subset (4 prompts per device), `max_new_tokens=64`, and paired
seeds `[42, 142, 242]`. Scorer calibration uses disjoint 64-prompt training and
32-prompt held-out splits. System replay uses paired seeds
`[42, 142, 242, 342, 442]`.

## 5. Planned Artifacts

### 5.1 Main Table JSON

Status: COMPLETE

Output:

- `main_table/results/main_table_v3.json`

Plan:

- Preserve the paper's baseline rows only when their result provenance and
  resource configuration can be verified.
- Replace all StateSpec rows with v3 online results.
- Include both `relative_goodput` and `latency_speedup`; do not call a goodput
  ratio "speedup".
- Include native resource metadata such as draft-device and target-worker
  counts.
- The JSON, rather than a generated LaTeX table, is the canonical table source.

### 5.2 Fig. 3: Ablation

Status: COMPLETE

Keep the original grouped-bar visual form.

Variants:

- StateSpec: reward-aware scheduler + online v3 tree.
- w/o Budget Scheduler: equal budget + online v3 tree, with the previously
  established no-pruning/fill-budget setting (`threshold=0`,
  `tree_width_mode=fill_budget`) used to expose synchronization tail latency.
- w/o Tree Constructor: the established system cost-aware scheduler + static
  chain (matching the final pre-v3 ablation definition).
- w/o Both: equal budget + static chain.

Metrics:

- Goodput.
- Total latency.
- Acceptance rate.

The plot will use normalized values with explicit direction arrows and will
also save the absolute values in JSON/CSV.

### 5.3 Fig. 4: Budget Sensitivity

Status: COMPLETE

Candidate design:

- Replace the dual-y-axis line chart with a budget-labeled trade-off plot:
  average round latency on the x-axis and goodput on the y-axis.
- Preserve an optional conventional line version for comparison.
- Use actual v3 runs at multiple budgets; no acceptance-rate synthesis.

### 5.4 Fig. 5: Network Robustness

Status: COMPLETE

Keep the original two-panel line form:

- Goodput under network latency.
- Average round latency under network latency.

Methods:

- Static Chain.
- GoodSpeed.
- DSSD, subject to confirming a comparable network-latency control.
- StateSpec v3.

Use actual method semantics or an explicitly labeled token/round trace replay.
Do not approximate StateSpec with a cost-only allocator.

### 5.5 Fig. 6: Straggler Robustness

Status: COMPLETE

Keep the original two-panel line form:

- Goodput under straggler stress.
- Ready-time tail gap under straggler stress.

Methods:

- Static Chain.
- GoodSpeed.
- Equal-Budget v3 Tree, exposing scheduler contribution under the same tree
  constructor.
- StateSpec v3.

Every active device must retain at least one speculative token.

### 5.6 Fig. 7: Scalability

Status: COMPLETE

Redesign as a strong/weak scaling comparison:

- Strong scaling: fixed total budget of 40.
- Weak scaling: 10 verification slots per active draft device.
- Device counts are finalized after runtime and active-device support checks.
- Report goodput and scaling efficiency without conflating the two budget
  regimes.

### 5.7 Scorer Calibration

Status: COMPLETE

Train the online scorer on a training split and evaluate it on a held-out
prompt split without updating model parameters during evaluation.

Outputs:

- Reliability/calibration histogram comparing mean predicted probability and
  empirical node acceptance by score bin.
- Per-bin sample counts.
- JSON summary containing ECE, Brier score, AUROC when defined, sample count,
  train/evaluation split, and checkpoint provenance.

The labels are computed only for uploaded tree nodes: positive when the
root-to-node path is a prefix of the target-accepted path, negative otherwise.

## 6. Validation Checklist

- [x] GPU preflight passes before every model-loading process.
- [x] StateSpec result metadata says `tree_constructor=v3`.
- [x] `v3_online_update=true` for all full StateSpec runs.
- [x] No result is read from a file whose name indicates `before_*_fix`.
- [x] Parameter sweeps use paired condition seeds.
- [x] Plot labels match computed statistics.
- [x] Weak and strong scaling are labeled separately.
- [x] DSI/DSSD resource differences are preserved in table metadata.
- [x] Figure PDFs have embedded/substituted Times-compatible fonts.
- [x] PNG and PDF dimensions match across paired subfigures.
- [x] All plotting scripts run without loading an LLM.

## 7. Progress Log

### 2026-07-27

- Created the isolated experiment plan.
- Confirmed that dependencies may be installed autonomously.
- Added an explicit result-integrity rule: parameter tuning and bug fixes are
  allowed and documented, while outcome fabrication and post-hoc seed
  selection are not.
- Audited the method APIs, dataset layouts, existing main/v3 results, and
  baseline resource differences.
- Implemented `common/model_in_loop_runner.py` with GPU preflight, post-load
  CUDA placement checks, model-path passthrough, isolated core outputs, and
  per-round ready-time traces.
- Created deterministic smoke, 16-prompt repeated-sweep, and disjoint 64/32
  calibration sample files under `configs/samples/`.
- GPU smoke test passed on `cuda:6` with the 0.5B/1.5B pair:
  `tree_constructor=v3`, online update enabled, 3 verification rounds,
  3 policy updates, 24 online examples, and exact aggregate/trace round
  agreement. The smoke output remains under `reports/`.
- Added a shared Times New Roman plotting style with 95% confidence-interval
  helpers and embedded TrueType PDF fonts.
- Fixed a pre-experiment accounting inconsistency in `edge_cloud_sim.py`: the
  StateSpec allocator now uses the shared 6 B/token transfer constant instead
  of a stale 4 B/token default. Actual transfer latency already used 6 B/token;
  this change aligns the scheduler's cost estimate with that accounting.
- Implemented independent execution and plotting scripts for the main table,
  Fig. 3, Fig. 4, Fig. 5, Fig. 6, Fig. 7, and scorer calibration.
- Chose a two-tier execution design after the measured GPU runtime audit:
  model-in-the-loop runs are used for the main table, v3 ablation, budget
  sensitivity, and scorer calibration. Network, straggler, and scalability
  sweeps use five-seed, 1,200-round system trace replay calibrated at the
  canonical 1x/4-device/40-budget operating point using main-table semantic
  and latency measurements. Calibration fits only an effective sequence-length
  factor for compute plus an accepted-work factor; fixed RTT and 6 B/token
  communication remain unscaled. Raw replay values and calibration factors
  are retained in every result.
- The replay implementation passed invariant tests: canonical operating points
  recover their source goodput/latency, allocation sums equal the budget, and
  StateSpec retains at least one token per active device through 20 devices.
- Explicit Matplotlib font registration passed: the generated PDF embeds
  `TimesNewRomanPSMT`.
- Started the four full canonical StateSpec v3 main-table runs. No figure is
  being generated from partial main-table output.
- Completed all four canonical StateSpec v3 main-table runs and generated the
  20-row `main_table_v3.json`. StateSpec exceeds the strongest baseline
  goodput by 1.63x/1.57x on GSM8K and 1.45x/1.47x on HumanEval for the
  0.5B/1.5B and 1.5B/7B pairs, respectively.
- Completed the three-seed Fig. 3 ablation. A diagnostic run exposed that the
  reward allocator is not the established scheduler for the static-chain
  ablation; that run is retained under `diagnostics/reward_mode/`. The
  corrected result uses the established system cost-aware allocator and
  restores the expected lower latency/higher goodput ordering versus the equal
  static chain.
- Generated the Fig. 3 grouped bars and shortened only the displayed x-axis
  labels to fit a double-column canvas; raw variant names remain unchanged in
  JSON/CSV.
- Completed the five-seed Fig. 5 network experiment (220 replay points).
  StateSpec goodput changes from 22.77 to 10.25 accepted tokens/s as fixed
  network latency increases from 1x to 20x; its advantage narrows at the most
  severe RTT, which is retained as a meaningful limitation rather than tuned
  away.
- Completed all 21 Fig. 4 model-in-the-loop runs. Budgets 24--48 form a
  statistically overlapping goodput plateau; budgets 64 and 80 reduce
  utilization to 15.7% and 13.4%, respectively, and lose goodput.
- Completed Fig. 6. The first pass incorrectly mixed a 16-prompt Equal-Tree
  absolute profile with the 100-prompt StateSpec main profile. All first-pass
  artifacts are retained under `fig6_straggler/diagnostics/mixed_profile/`.
  The corrected pass transfers the within-ablation Equal-Tree/StateSpec metric
  ratios onto the canonical StateSpec main profile. This produces 21.08 vs.
  22.77 tokens/s at 1x and preserves a controlled scheduler comparison.
- Under 8x straggler stress, StateSpec reduces the affected device's mean
  allocation from 6.64 to 2.35 while respecting the one-token floor. Its
  ready-tail gap is 0.761 s versus 4.287 s for Equal-Budget Tree.
- Completed Fig. 7 with 270 replay runs spanning 4--20 devices, fixed-budget
  strong scaling, and proportional-budget weak scaling.
- Removed the redundant `(a)` and `(b)` labels from Fig. 7 because they
  overlapped the legend and heatmap content. This is a presentation-only
  redraw; the scalability raw data, summaries, axes, and plotted values are
  unchanged.
- Added a non-destructive Fig. 7 candidate that replaces the per-method
  normalized efficiency heatmap with absolute proportional-budget goodput.
  The original efficiency figure remains unchanged. The candidate's left
  panel now reports only StateSpec under a fixed total verification budget of
  40, while the right panel carries the proportional-budget cross-method
  comparison. This removes the duplicated StateSpec proportional series and
  avoids canceling absolute throughput gaps through method-specific
  normalization.
- Extended the absolute-goodput candidate with 45 new Equal-Budget Tree
  replay records: nine proportional-budget device counts and five paired
  seeds. The existing 270 Static Chain, GoodSpeed, and StateSpec records were
  reused without rerunning and retain SHA-256
  `5154a6bd62dfb495aee1f8fc2a06d884ada187ffb66f50bbff4cb7c670f7e479`.
  Equal-Budget Tree is a resource-matched multi-device/tree baseline and uses
  its existing Fig. 6 profile and calibration. It grows from 21.1 to 39.7
  tokens/s (1.88x), whereas StateSpec grows from 22.8 to 55.3 tokens/s
  (2.43x); StateSpec's advantage therefore widens from 1.08x to 1.39x.
- Added a second non-destructive Fig. 7 candidate with StateSpec proportional
  scaling on the left and a fixed-total-budget-40 method heatmap on the
  right. Only 45 fixed-budget Equal-Budget Tree rows were newly replayed; the
  previous 315 rows and both older figures remain byte-for-byte unchanged.
  This candidate is retained as a diagnostic rather than silently replacing
  the preferred figure: under the fixed cap, Equal-Budget Tree realizes about
  34.8 drafted nodes per round while StateSpec realizes 9.9--20.0 because of
  their different utilization profiles and the active-device floor.
  Consequently, Equal-Budget Tree reaches 50.9 tokens/s at 20 devices versus
  StateSpec's 50.3 tokens/s, showing that a fixed budget cap is not a
  fixed-workload comparison.
- Added a third non-destructive Fig. 7 presentation candidate containing only
  the proportional-budget absolute-goodput heatmap. It reuses the existing
  315 proportional/core records, adds no simulation runs, and uses a
  7.05 x 2.30 inch canvas so the nine device counts remain readable in a
  moderately compact double-column figure.
- Started scorer training/calibration after GPU preflight. Both Qwen models
  passed the post-load CUDA placement check on `cuda:1`.
- Completed scorer calibration with 2,789 nodes from 32 held-out prompts.
  Checkpoint hashes before and after evaluation match exactly, and the frozen
  pass reports zero optimizer updates. The scorer reaches AUROC 0.864,
  class-weight-corrected ECE 5.50%, and Brier score 0.131. Raw weighted-output
  metrics are retained alongside corrected metrics.
- Revised the scorer-calibration figure for paper placement: retained the
  6.8-inch width, reduced the height from 3.4 to 2.6 inches, and removed the
  redundant `(a)`/`(b)` panel tags. This is a presentation-only change; all
  held-out predictions and reported metrics are unchanged.
- Added a non-destructive single-panel dumbbell preview for the calibration
  comparison. It reuses the same ten equal-frequency bins and leaves the
  existing combined PDF and PNG byte-for-byte unchanged pending a final
  presentation decision.
- Added a second non-destructive single-panel line preview using
  `Predicted acceptance` and the paper-aligned term `Verified acceptance`.
  The bar and dumbbell candidates remain byte-for-byte unchanged so the three
  visual encodings can be compared before selecting the paper version.
- Added a full-width violin-plus-line preview. The left panel replaces the
  overlapping normalized histograms with outcome-conditioned score violins,
  10th--90th percentile spans, IQRs, medians, and the held-out AUROC. It uses
  the same orange/blue palette as the right calibration lines, while all
  earlier figure candidates remain unchanged.
- Added a separate count-scaled violin candidate after confirming that the
  original histogram also used independently normalized densities. The new
  candidate scales each violin's maximum width linearly by class count
  (2,100 accepted versus 689 rejected, a 3.048x ratio), prints both counts,
  and retains the within-class KDE shape and percentile summaries.
- Finalized the canonical scorer figure as a normalized score histogram plus
  quantile line plot. The histogram uses gray/teal for rejected/accepted
  classes and prints their counts; the line plot uses distinct orange/blue
  for predicted/verified acceptance. No color is reused across panels because
  the panel semantics differ. All exploratory violin and dumbbell files remain
  available as non-canonical previews.
- Reduced the canonical Fig. 4 budget-sensitivity canvas from 6.8 x 3.4 inches
  to 6.8 x 2.8 inches. Margins were adjusted to preserve all bidirectional
  error bars, budget annotations, colorbar labels, legends, and axis labels.
- Re-ran the complete Budget 40 point in isolation for seeds 42/142/242 after
  CUDA preflight selected GPU 5 and both models passed placement checks on
  `cuda:5`. All 298 round traces are byte-for-byte identical to the archived
  originals, and every core metric has zero difference for every seed. The
  three validated reruns replaced the canonical records together under the
  predeclared all-or-none policy; the original records and raw-core outputs
  remain under `fig4_budget/diagnostics/budget40_rerun/snapshot/`.
- The reproducible Budget 40 result remains 31.232 +/- 1.037 accepted tokens/s.
  Seeds 142 and 242 require 101 and 103 verification rounds versus roughly 94
  in the neighboring plateau points, so the lower mean is a policy-trajectory
  effect rather than GPU load or one-off execution noise. Repeating only this
  point until it moves would be selective reporting.
- Added a non-destructive Fig. 4 candidate that keeps the latency-goodput
  tradeoff on the left and replaces the rate bars with actual drafted nodes
  and accepted tokens per round on the right. Both quantities and their 95%
  confidence intervals are derived from the same 21 raw model-in-the-loop
  runs. The candidate shows that effective drafting saturates near 10 nodes
  per round beyond Budget 24, making the declining nominal utilization
  interpretable as early stopping of low-utility expansion. The canonical
  Fig. 4 PDF and PNG remain byte-for-byte unchanged pending selection.
- Added confidence intervals to the Fig. 4 rate bars and Fig. 7 scaling bars,
  and visually inspected every combined and standalone PNG for overlap.
- Strengthened `reports/validate_artifacts.py` to check raw row counts, paired
  seeds, the StateSpec active-device allocation floor, relative-transfer
  provenance, frozen scorer updates, prediction counts, Times New Roman
  embedding, and paired canvas dimensions.
- Final strict artifact validation: `PASS`, with no missing data or figures.
  `git diff --check` also passes. Temporary font/canvas test files and Python
  bytecode caches were removed.

## 8. Dependency Log

- Temporary PDF inspection used `pypdf==6.14.2` and `pymupdf==1.28.0` installed
  under `/tmp/statespec_pdf_tools`; these do not affect experiment execution.
- Experiment Python: `/root/miniforge3/envs/sd/bin/python`, PyTorch
  `2.11.0+cu130`.
- NumPy `2.4.4`, Matplotlib `3.10.9`, Transformers `5.6.2`.
- Times New Roman: system font at
  `/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf`.
