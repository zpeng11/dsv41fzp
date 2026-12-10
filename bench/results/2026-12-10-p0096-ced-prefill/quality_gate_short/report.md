# D0062 Tier B2 Quality Gate Report — PASS

- **Version**: `0.1.95` (`658edbfa57e47eacab4e45b2c93e6fb296d87506`, dirty=`False`)
- **Timestamp (UTC)**: `2026-12-10T03:11:46Z`
- **Hardware**: `x86_64` / `Intel(R) Xeon(R) Platinum 8350C CPU @ 2.60GHz` (affinity CPUs: `58`)
- **Logits Transport**: baseline=`stdio_extension`, candidate=`stdio_extension`
- **Prompts Evaluated**: `1`

## Summary Metrics

| Metric | Value |
| --- | --- |
| Verdict | **PASS** |
| Greedy token agreement | 1.000000 (2/2) |
| Top-1 agreement | 1.000000 (3/3) |
| Max abs logits error | 0 |
| Max rel logits error | 0 |
| Min cosine similarity | 1.000000 |
| Teacher-forced NLL delta | 0.0 |
| Perplexity delta (rel) | 0.0 |
| Needle hit rate (base / cand) | None / None |
| DSML valid rate (base / cand) | None / None |

## Per-Prompt Breakdown

| Prompt | Category | Tokens | Greedy Agree | Top-1 Agree | Max Abs Err | Min Cosine |
| --- | --- | --- | --- | --- | --- | --- |
| `short_text_hello` | `short_text` | 2 | 1.0000 | 1.0000 | 0 | 1.000000 |
