Main experiment run log
=======================

Run date: 2026-05-07

Completed:
- Dataset: GSM8K
- Sample file: `./data/gsm8k/sample_100_4d.json`
- Seed: `42`
- `max_new_tokens`: `128`
- Multi-draft budget: `N_max=40`
- Single-draft DSSD gamma: `10`
- Single-draft DSI lookahead: `10`
- DSI target servers: `7`
- StateSpec mode: `allocate_mode=reward`
- Model pairs:
  - `Qwen2.5-0.5B-Instruct + Qwen2.5-1.5B-Instruct`
  - `Qwen2.5-1.5B-Instruct + Qwen2.5-7B-Instruct`

Result files:
- `gsm8k_main_results.jsonl`: raw per-run machine-readable records.
- `gsm8k_main_summary.csv`: compact CSV table.
- `gsm8k_main_summary.md`: Markdown summary table.

Not completed:
- HumanEval was not run because no local HumanEval JSON/JSONL file exists under
  `data/`, and `datasets.load_dataset("openai/openai_humaneval")` failed in the
  current environment because the configured SOCKS proxy requires the missing
  `socksio` dependency.

Code note:
- DSSD needed a compatibility fix for the `1.5B + 7B` pair because the draft
  and target vocab sizes differ. The DSSD resampling path now pads/truncates the
  draft distribution to the target distribution length before computing
  `p_j - q_j`.
