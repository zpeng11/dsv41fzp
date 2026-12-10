# D0062 Tier B2 Quality Gate Report — FAIL

- **Version**: `0.1.95+dirty` (`658edbfa57e47eacab4e45b2c93e6fb296d87506`, dirty=`True`)
- **Timestamp (UTC)**: `2026-12-10T03:28:08Z`
- **Hardware**: `x86_64` / `Intel(R) Xeon(R) Platinum 8350C CPU @ 2.60GHz` (affinity CPUs: `58`)
- **Logits Transport**: baseline=`stdio_extension`, candidate=`stdio_extension`
- **Prompts Evaluated**: `1`

## Summary Metrics

| Metric | Value |
| --- | --- |
| Verdict | **FAIL** |
| Greedy token agreement | 0.000000 (0/4) |
| Top-1 agreement | 0.000000 (0/1) |
| Max abs logits error | 10.3149 |
| Max rel logits error | 453662 |
| Min cosine similarity | 0.866825 |
| Teacher-forced NLL delta | 0.20465812428172114 |
| Perplexity delta (rel) | 0.22710547567766917 |
| Needle hit rate (base / cand) | None / None |
| DSML valid rate (base / cand) | None / None |

## Failed Checks

- `max_rel_error=453662 > 100.0`
- `min_cosine_similarity=0.866825 < 0.9`

## Per-Prompt Breakdown

| Prompt | Category | Tokens | Greedy Agree | Top-1 Agree | Max Abs Err | Min Cosine |
| --- | --- | --- | --- | --- | --- | --- |
| `code_cpp_algorithm` | `code` | 16 | 0.0000 | 0.0000 | 10.3149 | 0.866825 |
