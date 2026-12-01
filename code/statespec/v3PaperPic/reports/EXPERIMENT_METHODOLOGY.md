# Experiment Methodology

## Evidence Tiers

The artifacts in this directory deliberately separate two kinds of evidence.

1. **Model-in-the-loop experiments** execute the Qwen draft and target models,
   build actual draft trees/chains, verify their candidates, and compute
   analytical system latency from the resulting work. The main table,
   ablation, budget sensitivity, and scorer calibration use this mode.
2. **Model-calibrated system trace replay** studies many network/device settings
   without repeating identical LLM forward passes. It uses measured semantic
   acceptance and budget utilization from the canonical main experiment, then
   replays 1,200 rounds of dynamic compute/bandwidth conditions for five paired
   seeds. Network, straggler, and scalability figures use this mode.

The result files and manifests identify the mode explicitly.

## Replay Calibration

For each method, the replay first runs the canonical setting: four draft
devices, total budget 40, network multiplier 1, and no injected straggler. A
binary search fits an effective sequence-length factor so the analytical
compute terms recover the measured mean round latency. Fixed RTT and 6 B/token
communication are never multiplied by this factor. An accepted-work factor
then aligns goodput with the corresponding measured main-table row. Both
factors are held fixed across every point in the sweep. Result files retain:

- uncalibrated goodput and latency;
- calibrated goodput and latency;
- both calibration factors;
- the source main-table row;
- the five paired seeds.

This calibration anchors absolute scale while leaving each curve's response to
the swept system parameter determined by the shared cost model.

## Method-Specific Replay Rules

- **Static Chain:** equal budget over all active devices and synchronous
  `max(draft + upload)` waiting.
- **GoodSpeed:** the same semantic marginal-gain allocation implemented by the
  baseline. It does not consume device latency or bandwidth as allocator input.
- **DSSD:** one strongest draft device, chain length 10, and one target server.
- **Equal-Budget Tree:** equal budget and the v3 scorer/constructor family. It
  uses the established Fig. 3 no-pruning/fill-budget setting so static quotas
  are not masked by confidence pruning. Its canonical replay profile is not
  taken directly from that 16-prompt experiment. Instead, each
  Equal-Tree/StateSpec metric ratio measured in the paired Fig. 3 A/B runs is
  applied to the 100-prompt main-table StateSpec profile. This preserves the
  controlled ablation effect without mixing absolute values from different
  prompt sets. The exact ratios, anchor row, and transferred profile are saved
  in the Fig. 6 manifest.
- **StateSpec:** online reward/cost allocation with an explicit minimum of one
  token per active device and synchronous max-ready waiting.

For Fig. 3, `w/o Tree Constructor` follows the project's established
cost-aware static-chain ablation. A reward-per-node static-chain diagnostic was
also run during this artifact build; it is retained separately because
chain-prefix utility decays nonlinearly with chain length and is not the
declared ablation setting.

All methods use 6 B per transferred token and
`2 * parameters * sequence_length * token_count / FLOPS` for compute.

The initial Fig. 6 replay that directly mixed the 16-prompt and 100-prompt
absolute profiles is excluded from paper claims but retained, with raw data,
summary, logs, and figures, under
`fig6_straggler/diagnostics/mixed_profile/`.

## Randomness

Each repeat seed controls:

- multiplicative compute and bandwidth noise;
- periodic compute and bandwidth variation;
- abrupt bandwidth drop and burst events;
- repeat-level background load;
- round-level semantic difficulty variation.

The same seed is reused at every value of a sweep, producing paired traces.
No seed is selected or discarded based on its outcome.

## Scorer Calibration

The v3 scorer is updated online on 64 GSM8K prompts. Its parameters are then
frozen and evaluated on 32 disjoint prompts. Every uploaded node contributes
one score/label pair. The checkpoint hash is asserted unchanged before and
after held-out evaluation. Calibration output reports equal-frequency bins,
Brier score, ECE, AUROC, class counts, and accepted/rejected score
distributions. The online loss uses a positive-class weight of two, so its raw
sigmoid output is a weighted posterior rather than an acceptance probability.
For reliability metrics and the calibration bars, the reported probability
uses the analytic inverse
`p = q / (w - (w - 1) * q)`, with `w = 2`; both raw and corrected metrics are
retained. This monotonic correction does not alter construction decisions,
score ordering, or AUROC.
