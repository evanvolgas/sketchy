# Does the release check help on real retail volumes?

## Plan fixed before running the collector

Use [the same public workbook and evaluation days](retail.md) as the distribution replay. Keep invoice assignment and the 2% cohort identical. The 97 opportunities for a one-day 100× error are already known. The experiment asks what happens when the comparison ledger is right, has the same error, or lags an authorized change. No production ledger was available. All control values and injected errors are simulated. **No threshold selection on the evaluation days.**

Use the read-only Rust PostgreSQL collector and one synthetic line key per observed workbook row. Convert unit prices to integer millionths of a pound after checking rounding error. The join compares unit prices directly, without weighting prices by order quantity. Evaluate all 111 days with records. Report the other 19 days separately as unknown. Use the seven observed trading days immediately before each candidate as a rolling, row-weighted baseline. Require 200 lines in a reference or candidate for statistical evidence. Configure a 10-percentage-point shape review as advisory and a one-percentage-point increase in the share of prices at or above £100 as a single-window incident. This is a release decision, independent of the earlier seasonal incident study. Report holds separately from rejections and warnings.

| Candidate | Ledger | Question |
|---|---|---|
| Original | Original | What gets blocked on untouched transactions? |
| Wrong unit on the 2% invoice cohort | Original | Is every affected line accounted for? |
| Same wrong unit | Same error | How often can drift rescue a shared defect? |
| Authorized 20% discount on positive amounts | Discounted | Can an intended change get through? |
| Same authorized discount | Original | How often does a stale control cause an unnecessary block? |
| Swap a pair of unequal amounts | Original | Does key reconciliation catch an unchanged distribution? |
| Same swap | Same swap | Is the release indistinguishable under a shared mistake? |

Use one independent pre-audit count of intended affected lines for each scenario. Require the reported mismatch count to agree. The two shared-error cases test a failure of evidence independence. The stale-promotion case tests false blocks. Report decisions and extra gates above the paired untouched day, without implying a real-world error rate or incremental production recall. Keep release outcomes separate from interventions by humans. For each case collect aggregate counts and statistics only.

## Results

With the original amounts as a simulated price ledger, the Rust PostgreSQL runner rejected all 97 affected unit-error days and all 111 price swaps. **When both records shared the error, 44 of the 97 unit-error days and all 111 swaps passed.** A stale price list also made every authorized promotion look wrong. This is why the source of the control matters more than another choice of distance metric.

| Case | Eligible days | Pass | Hold | Reject | Shape warnings |
|---|---:|---:|---:|---:|---:|
| Unchanged | 111 | 111 | 0 | 0 | 5 |
| 100× with original control | 97 | 0 | 0 | 97 | 6 |
| 100× with same error in control | 97 | 44 | 53 | 0 | 6 |
| Discount with authorized prices | 111 | 111 | 0 | 0 | 72 |
| Discount with stale control | 111 | 0 | 0 | 111 | 72 |
| Price swap with original control | 111 | 0 | 0 | 111 | 5 |
| Price swap with same swap in control | 111 | 111 | 0 | 0 | 5 |

The cohort covered 5,619 changed lines. The other 14 dates had no price change from the assignment and remain in the logs. The two swap scenarios had exactly the same histogram distances and tail changes as their respective unchanged days. The original control found 222 wrong amounts. The discount changed 254,005 lines. An automatic interruption on every shape review would have demanded attention on 72 authorized promotions.

All 111 original days passed the release check, so each listed block was additional to the untouched day. Business impact of the real transactions is unknown. None of the 19 days without records was assumed to have passed. The earlier [51 of 97](retail.md) result measures incremental incident openings with a seasonal policy. Here the 53 holds use a different reference, threshold and objective. The two numbers do not demonstrate a two-day gain.

## Follow-up after seeing the results

We added an optional [ledger readiness check](../integrations/pilot/README.md#wait-for-a-control-that-is-still-catching-up) and repeated the complete matrix twice. The initial run and repeated unguarded run agreed on all 777 cases. In the second replay the job required version 2. Both the ledger rows and the close record were labeled version 1 in the deliberately stale case and version 2 otherwise. The check **changed all 111 stale-control rejections to holds** and left every other decision unchanged. A hold still delays publication. It tells the operator to wait for the upstream ledger before treating the amounts as proven defects. Marking the stale version current would defeat this safeguard.

This tests the handling of honest metadata under an introduced delay. It cannot prove metadata accuracy, establish independence, or detect two sources that share the same bad values. The two interchangeable swaps demonstrate a fundamental limit. Independent recorded prices, currency or authorization records are still needed. The promotional case demonstrates why the upstream close record and a retry deadline belong in the owner agreement.

## Reproduce

Use the [download and checksum instructions](retail.md#reproduce) for D. Chen's [Online Retail](https://doi.org/10.24432/C5BW33), UCI Machine Learning Repository, 2015, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [Rust harness](../examples/retail_gate.rs) builds modified versions in a disposable PostgreSQL 17 instance on a random loopback port. It needs Docker and OpenSSL. It creates no permanent source tables. Only synthetic line keys, prices, tick numbers and control stamps enter the database. The collector uses a restricted login. The output is daily aggregates. The writer and simulated ledger originate in one test harness.

```sh
set -o pipefail
cargo run --locked --release --example retail_gate -- "$work/retail.xlsx" |
  cmp - research/results/product/retail-gate.jsonl
cargo run --locked --release --example retail_gate -- "$work/retail.xlsx" --guarded |
  cmp - research/results/product/retail-guarded.jsonl
```

See [original results](results/product/retail-gate.jsonl) and [version-checked results](results/product/retail-guarded.jsonl). In these logs `errors` is the raw number of disagreements even when `pending` means they cannot be used as a decision input. The day number is the number of calendar days since December 1, 2010. The job uses a separate consecutive index of observed trading days. The test covers price conversion and swaps with a known line mapping. It cannot measure changes in quantities, currency, missing entire invoices in both sources, or the cost to an on-call team.
