# Additional Required Experiments

This directory contains additional trace-driven system experiments that complement
the main comparison and ablation experiments.

The experiments reuse semantic statistics from:

- `results/main_experiments/gsm8k_main_summary.csv`
- model pair: `Qwen2.5-0.5B-Instruct + Qwen2.5-1.5B-Instruct`

The goal is to cover the minimum extra dimensions expected for a systems paper:
scalability, budget sensitivity, and robustness under heterogeneous edge
conditions. These runs do not overwrite the main experiment or ablation results.

## Generated Files

- `results/scalability.csv`
- `results/budget_sensitivity.csv`
- `results/heterogeneity_robustness.csv`
- `results/additional_required_summary.json`
- `figures/scalability_goodput.{png,pdf}`
- `figures/budget_sensitivity.{png,pdf}`
- `figures/heterogeneity_robustness.{png,pdf}`

## Key Results

### Scalability

Total verification budget scales as 10 slots per draft device.

| Devices | Static Chain | GoodSpeed | StateSpec |
|---:|---:|---:|---:|
| 4 | 10.75 | 13.68 | 19.58 |
| 8 | 18.58 | 22.29 | 31.38 |
| 12 | 24.87 | 28.60 | 39.97 |
| 16 | 28.03 | 33.25 | 46.61 |
| 20 | 31.85 | 37.65 | 52.67 |

Metric: goodput, accepted tokens/s.

### Budget Sensitivity

| Budget | StateSpec Goodput | StateSpec Round Latency |
|---:|---:|---:|
| 20 | 18.06 | 0.315 |
| 30 | 18.66 | 0.451 |
| 40 | 19.58 | 0.583 |
| 50 | 19.86 | 0.712 |
| 60 | 20.15 | 0.846 |
| 80 | 20.44 | 1.100 |

StateSpec benefits from larger verification budgets, but the goodput gain
diminishes as per-round latency grows.

### Heterogeneity Robustness

| Heterogeneity Scale | Static Chain | GoodSpeed | StateSpec |
|---:|---:|---:|---:|
| 0.5 | 10.69 | 13.34 | 19.16 |
| 1.0 | 10.75 | 13.68 | 19.58 |
| 1.5 | 10.79 | 13.80 | 19.99 |
| 2.0 | 10.83 | 13.90 | 20.37 |
| 3.0 | 10.83 | 14.12 | 21.06 |
| 4.0 | 10.69 | 14.35 | 21.77 |

Metric: goodput, accepted tokens/s. StateSpec remains consistently above the
multi-device chain baselines and can exploit heterogeneity by shifting work away
from straggling devices.
