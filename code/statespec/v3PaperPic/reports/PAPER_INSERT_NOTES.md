# Paper Insertion Notes

This file summarizes the final `v3PaperPic` artifacts. Values are copied from
the JSON/CSV summaries; figures are not used as data sources.

## Main Table

Canonical source: `main_table/results/main_table_v3.json`

StateSpec v3 goodput improvements over the strongest measured baseline (DSI):

| Dataset | Model pair | StateSpec | Best baseline | Improvement |
|---|---:|---:|---:|---:|
| GSM8K | 0.5B/1.5B | 22.77 | 13.94 | 63.3% |
| GSM8K | 1.5B/7B | 7.58 | 4.84 | 56.7% |
| HumanEval | 0.5B/1.5B | 13.36 | 9.20 | 45.2% |
| HumanEval | 1.5B/7B | 4.51 | 3.08 | 46.7% |

Use `relative_goodput_vs_vanilla` for a goodput ratio and
`latency_speedup_vs_vanilla` for a total-latency speedup. Do not describe one
as the other. DSI's seven target workers are retained in the resource metadata
and should be stated when discussing resource fairness.

## Fig. 3: Ablation

Artifact: `fig3_ablation/figures/fig3_ablation.pdf`

The three-seed means (95% confidence intervals) are:

| Variant | Goodput (token/s) | Round latency (s) | Acceptance (%) |
|---|---:|---:|---:|
| StateSpec | 31.23 +/- 1.04 | 0.222 +/- 0.007 | 73.08 +/- 0.80 |
| w/o scheduler | 28.91 +/- 0.37 | 0.614 +/- 0.008 | 53.43 +/- 0.00 |
| w/o tree | 14.68 +/- 0.57 | 1.210 +/- 0.040 | 54.14 +/- 0.90 |
| w/o both | 14.48 +/- 0.11 | 1.242 +/- 0.009 | 56.02 +/- 0.00 |

Supported interpretation: the scheduler primarily removes synchronization
latency, while the learned tree is responsible for most of the semantic
acceptance and goodput gain. The scheduler-only static-chain result should not
be described as improving acceptance; its measured benefit is lower latency
and slightly higher goodput than the equal static chain.

Suggested caption:

> Ablation on GSM8K with the 0.5B/1.5B model pair. Bars report means over
> three paired runs and error bars show 95% confidence intervals. Removing the
> scheduler increases synchronization latency, whereas replacing the learned
> tree with a static chain sharply reduces goodput and acceptance.

## Fig. 4: Budget Sensitivity

Artifact: `fig4_budget/figures/fig4_budget_tradeoff.pdf`

The 24--48 budget range forms a broad goodput plateau (32.67--32.77 token/s
at budgets 24, 32, and 48). Budget 40 has a wider confidence interval and
overlaps this plateau. At budgets 64 and 80, utilization falls to 15.7% and
13.4%, and goodput falls to 29.25 and 30.02 token/s. The defensible conclusion
is robustness over a moderate budget range followed by diminishing returns,
not a uniquely optimal budget of 40.

Suggested caption:

> StateSpec sensitivity to the per-round verification budget. Point labels
> denote budgets; error bars show 95% confidence intervals over three paired
> runs. Goodput is stable over moderate budgets and decreases once additional
> capacity cannot be converted into useful speculative nodes.

## Fig. 5: Network Robustness

Artifacts:

- Combined: `fig5_network/figures/fig5_network_combined.pdf`
- Separate equal-size panels: `fig5_network/figures/fig5_network_goodput.pdf`
  and `fig5_network/figures/fig5_network_round_latency.pdf`

Across five paired 1,200-round traces, StateSpec changes from 22.77 token/s
and 0.335 s at 1x fixed network latency to 10.25 token/s and 0.746 s at 20x.
Its advantage remains clear under moderate delay but converges with GoodSpeed
at the extreme 20x point. This is an interpretable limitation: once fixed RTT
dominates the round, workload placement has less latency to optimize.

Suggested caption:

> Goodput and average round latency as device fixed network latency is scaled
> from 1x to 20x. Lines show five-seed means and shaded bands show 95%
> confidence intervals over paired dynamic traces.

## Fig. 6: Straggler Robustness

Artifacts:

- Combined: `fig6_straggler/figures/fig6_straggler_combined.pdf`
- Separate equal-size panels:
  `fig6_straggler/figures/fig6_straggler_goodput.pdf` and
  `fig6_straggler/figures/fig6_straggler_tail_gap.pdf`

At 1x/8x stress, StateSpec goodput is 22.77/6.00 token/s, compared with
21.08/3.09 for Equal-Budget Tree. StateSpec reduces the stressed device's mean
allocation from 6.64 to 2.35 nodes while retaining the one-node floor. Its
ready-time tail gap rises from 0.050 to 0.761 s, versus 0.238 to 4.287 s for
Equal-Budget Tree. These allocation and tail-gap measurements establish the
mechanism behind the goodput trend.

The excluded mixed-profile diagnostic is retained under
`fig6_straggler/diagnostics/mixed_profile/`; it must not be used in the paper.

Suggested caption:

> Robustness to a persistent draft-device straggler. Stress jointly reduces
> one device's compute and bandwidth and increases its fixed latency. Lines
> show five-seed means and shaded bands show 95% confidence intervals.
> StateSpec preserves at least one node per active device while shifting excess
> work away from the straggler.

## Fig. 7: Scalability

Artifact: `fig7_scalability/figures/fig7_scalability.pdf`

With 4 to 20 draft devices, StateSpec goodput increases from 22.77 to 50.35
token/s under a fixed total budget of 40 and to 55.33 token/s under a budget of
10 nodes per device. Under proportional scaling, StateSpec reaches 2.43x
goodput and 48.6% scaling efficiency at 20 devices; Static Chain and GoodSpeed
reach approximately 42% efficiency. The fixed-budget bars should be described
as latency-oriented strong scaling, not increased verification capacity.

Suggested caption:

> StateSpec scaling under a fixed total verification budget and a
> proportional budget of ten nodes per draft device. The heatmap reports
> proportional-budget scaling efficiency relative to four devices.

## Scorer Calibration

Artifact: `scorer_calibration/figures/scorer_calibration.pdf`

The frozen 32-prompt split contains 2,789 uploaded nodes (2,100 accepted and
689 rejected). The checkpoint hashes before and after this pass are identical,
and the aggregate records zero updates. The scorer reaches AUROC 0.864,
class-weight-corrected ECE 5.50%, and Brier score 0.131. Empirical acceptance
increases monotonically from 32.3% to 100% across the ten equal-frequency
score bins. The raw weighted sigmoid has ECE 9.07% and Brier score 0.141; these
values remain in the summary rather than being discarded.

Suggested caption:

> Held-out calibration of the online node scorer after training on a disjoint
> 64-prompt stream. The left panel compares accepted and rejected score
> distributions; the right panel reports predicted and empirical acceptance
> over equal-frequency score bins. Probabilities analytically undo the
> positive-class weighting used by online BCE training. The frozen evaluation
> contains 2,789 nodes and achieves AUROC 0.864 and ECE 5.50%.
