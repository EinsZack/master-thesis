# v3PaperPic

This directory is the isolated workspace for the StateSpec v3 paper tables and
figures. See `EXPERIMENT_PLAN.md` for experiment definitions, reproducibility
rules, status, and the progress log.

No script in this directory may overwrite artifacts outside `v3PaperPic/`.

## Environment

```bash
cd /root/projects/statespec
PY=/root/miniforge3/envs/sd/bin/python
```

Every model-loading script performs `nvidia-smi`, PyTorch CUDA, and post-load
model-placement checks. CPU fallback is rejected.

## Reproduction Order

Experiment execution and plotting are separate. Run in this order:

```bash
# Canonical StateSpec v3 rows and the main-table JSON
$PY v3PaperPic/main_table/scripts/run_statespec_v3.py
$PY v3PaperPic/main_table/scripts/build_main_table.py

# Model-in-the-loop ablation and budget sensitivity
$PY v3PaperPic/fig3_ablation/scripts/run_experiment.py
$PY v3PaperPic/fig3_ablation/scripts/plot.py
$PY v3PaperPic/fig4_budget/scripts/run_experiment.py
$PY v3PaperPic/fig4_budget/scripts/plot.py

# Model-calibrated system replay and figures
$PY v3PaperPic/fig5_network/scripts/run_experiment.py
$PY v3PaperPic/fig5_network/scripts/plot.py
$PY v3PaperPic/fig6_straggler/scripts/run_experiment.py
$PY v3PaperPic/fig6_straggler/scripts/plot.py
$PY v3PaperPic/fig7_scalability/scripts/run_experiment.py
$PY v3PaperPic/fig7_scalability/scripts/plot.py
$PY v3PaperPic/fig7_scalability/scripts/run_equal_tree_extension.py
$PY v3PaperPic/fig7_scalability/scripts/plot_absolute_goodput_preview.py
$PY v3PaperPic/fig7_scalability/scripts/run_equal_tree_fixed_extension.py
$PY v3PaperPic/fig7_scalability/scripts/plot_proportional_fixed_preview.py
$PY v3PaperPic/fig7_scalability/scripts/plot_heatmap_only_preview.py

# Frozen held-out scorer calibration
$PY v3PaperPic/scorer_calibration/scripts/run_experiment.py
$PY v3PaperPic/scorer_calibration/scripts/plot.py

# Strict final validation
$PY v3PaperPic/reports/validate_artifacts.py
```

Fig. 6 depends on the equal-budget v3 profile produced by Fig. 3. Fig. 5,
Fig. 6, and Fig. 7 depend on `main_table_v3.json`. The optional Fig. 7
absolute-goodput candidate reuses the Equal-Budget Tree profile and
calibration recorded by Fig. 6.

## Canonical Outputs

- `main_table/results/main_table_v3.json`
- `fig3_ablation/figures/fig3_ablation.pdf`
- `fig4_budget/figures/fig4_budget_tradeoff.pdf`
- `fig5_network/figures/fig5_network_combined.pdf`
- `fig6_straggler/figures/fig6_straggler_combined.pdf`
- `fig7_scalability/figures/fig7_scalability.pdf`
- `scorer_calibration/figures/scorer_calibration.pdf`

The non-destructive Fig. 7 absolute-goodput candidate is stored at
`fig7_scalability/figures/fig7_scalability_absolute_goodput_preview.pdf`.
The alternative proportional-left/fixed-right candidate is stored at
`fig7_scalability/figures/fig7_scalability_proportional_fixed_preview.pdf`.
The wide standalone proportional-budget heatmap is stored at
`fig7_scalability/figures/fig7_scalability_heatmap_only_preview.pdf`.

PNG counterparts and editable CSV/JSON summaries are generated beside these
files. `reports/EXPERIMENT_METHODOLOGY.md` documents the evidence tiers and
calibration procedure.
