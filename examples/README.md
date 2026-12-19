# Sketchy examples

| I want to… | Start here |
|---|---|
| Understand why two passing tables can fail together | [Read one decision from start to finish](../docs/how-it-works.md) |
| Measure what changed between two CSVs | [Change one price](#compare-your-own-files) |
| See what makes a job stop | [Try all three verdicts](#try-all-three-verdicts) |
| Learn limits from earlier batches | [Fit and test on different days](../docs/learning.md) |
| See who would get interrupted | [Preview the alert timeline](#decide-when-to-interrupt-someone) |

Run these from the repository root in the same Bash or zsh session. The examples use local files and `jq` to show the parts of each result that matter. No database, credentials or running server required.

```sh
set -o pipefail
cargo build --locked --release
sk=./target/release/sketchy
```

To start without hand-picked thresholds, run `"$sk" demo learn`. The [learning walkthrough](../docs/learning.md) shows how to score new windows and review missed failures.

## Try all three verdicts

The [orders draft](wap/audit.json) requires zero mismatched units. Change just the evidence for that check. Each command prints a decision without modifying the file.

```sh
"$sk" call audit < examples/wap/audit.json | jq '{verdict, warnings}'

jq 'del(.checks.unit_mismatches)' examples/wap/audit.json |
  "$sk" call audit | jq '{verdict, holds}'

jq '.checks.unit_mismatches = 1' examples/wap/audit.json |
  "$sk" call audit | jq '{verdict, violations}'
```

| Reported mismatches | Result | Why |
|---|---|---|
| 0 | **pass** | Prices shifted 16 percentage points against history. The policy treats this as a warning. |
| Missing | **hold** | Nobody supplied the required count. Missing evidence cannot stand in for zero. |
| 1 | **reject** | One mismatch exceeds the allowed zero. |

For a pipeline, use `gate` to stop on any non-pass. This [two-table release](wap/release.json) **intentionally exits nonzero**. Orders and payments pass individually, but payments refer to three missing order IDs. The summary goes to stderr and the full receipt goes to stdout.

```sh
"$sk" gate release < examples/wap/release.json >/dev/null
```

Run the [dbt and PostgreSQL rehearsal](../integrations/pilot/README.md) to see the old data stay visible until a correction passes.

[Review the release](../docs/release.md) to see which checks share an upstream input and how to catch a customer swap with warehouse SQL. [Diagnose subtler changes](../docs/diagnostics.md) with row relationships, PCA, embeddings and one combined review.

## Compare your own files

Start with two exports of the same numeric column. For example, compare two complete Mondays from the same store. You can do this without training a model or setting an alert threshold.

Try this tiny example first. The price on line item 3 changes from 4 to 6. Run from the repository root after building Sketchy.

```sh
sk=./target/release/sketchy
files=$(mktemp -d "${TMPDIR:-/tmp}/sketchy.XXXXXXXX")
printf 'id,price\n1,2\n2,3\n3,4\n4,8\n5,100\n' > "$files/prior.csv"
printf 'id,price\n1,2\n2,3\n3,6\n4,8\n5,100\n' > "$files/today.csv"

# Reuse the example's price ranges. The comparison only measures differences.
jq '.contract.fields[0].policy' examples/wap/audit.json > "$files/price.json"
"$sk" compare "$files/price.json" "$files/prior.csv" "$files/today.csv" |
  jq '{before: .reference.bins, after: .current.bins, largest_change}'
```

Read `[3, 1, 1]` as three prices under $5, one from $5 to under $100, and one at least $100. The second file gives `[2, 2, 1]`. One price crossed $5. The share below that boundary went from 3/5 to 2/5, so `delta_pp` is `-20`. With five rows, a single edit moves the result a lot.

**For your actual CSVs**, change the paths, exact column header and boundaries below. Supply increasing numbers in the same units as your data. Run in the same shell as above.

```sh
before="$files/prior.csv"
after="$files/today.csv"
column=price
cuts='[5,100]'
"$sk" describe "$column" "$before" | jq '{valid, nulls, invalid, min, max, quantiles}'
jq --arg col "$column" --argjson cuts "$cuts" '
  .contract.fields[0].policy | .layout = {column:$col, cuts:$cuts}
' examples/wap/audit.json > "$files/compare.json"
"$sk" compare "$files/compare.json" "$before" "$after" |
  jq '{reference, current, largest_change}'
```

Check the row counts and missing values before interpreting the change. The files need a UTF-8 CSV header. [See the quoting and missing-value rules](../docs/learning.md#from-a-csv-to-the-next-decision).

`compare` looks at the selected values as a group. It ignores the ID column. Swap the prices on two orders and both counts stay identical. Use a [keyed comparison](../docs/release.md#reconcile-by-key) to check individual assignments. To learn whether the change is unusual for a Monday, [bring more history](../docs/learning.md#use-your-own-data).

## Measure price drift

```sh
"$sk" compare examples/price.json OnlineRetail.csv different.csv |
  jq '{reference, current, shape, shape_upper_bound, largest_change}'
```

The [price policy](price.json) compares the share of valid values below each price boundary. The largest gap is at £5. The share falls from **89.09% to 70.03%**, a drop of **19.06 percentage points**. The reference covers part of a day and the current file spans more than a year. Compare similar periods before treating that shift as a fault.

Check the row counts first. The reference has 999 valid prices, the current file 971. Neither has missing or invalid prices. `shape` measures the largest gap at a known boundary. A zero means the bins agree. A null means there was too little information to compare them. A null `largest_change` alone cannot distinguish these cases. `compare` describes the files without applying minimum support or alert rules.

## Find a change hidden inside a bucket

```sh
"$sk" call shape_check < examples/shape.json |
  jq '{first: .original.status, inspect: .original.inspect, second: .refined.status, gap: .refined.evidence.shape}'
```

The first result is `unresolved`. The original counts match, but the bucket from 400 to 500 cents could hide a shift larger than the 5% threshold. The [fixture](shape.json) includes a second count split at 450 cents. It reveals a **7 percentage point** gap (`0.07`), so the second result is `at_or_above`. For real data, recount the same two snapshots with the extra boundary.

## Decide when to interrupt someone

Here a tick is one scheduled hourly close. Both tools simulate outcomes. No messages are sent.

```sh
"$sk" call alert_preview < examples/alerts.json | jq -c '.events[] | {tick, route}'
"$sk" call route_backtest < examples/attention.json |
  jq '{selected, winner: .scores[.selected]}'
```

The [preview](alerts.json) proposes an owner notice at hour 2, a page at hour 4 and resolution at hour 6. The fix passed at hour 4, but readers still had stale data.

The [backtest](attention.json) uses a separate labeled history. It chooses the second policy (index 1), warning after two ticks and paging after three. It meets the example’s zero-miss budget with two notices and one page. Set the page budget to zero and try again. No candidate can cover the required page within that budget, so `selected` becomes `null`.

```sh
jq '.budgets.max_pages = 0' examples/attention.json |
  "$sk" call route_backtest | jq .selected
```

### Would the winner miss a shorter incident?

Reserve a later interval with `holdout`. This synthetic drill repeats the schedule with one change. Readers recover at hour 18 instead of 20. Hours 16 and 17 still warrant a page, even though service recovers before the winning policy would have paged.

```sh
jq '
  .holdout = {first_tick:11, budgets:.budgets} |
  .observations += (.observations | map(.tick += 10)) |
  .labels += (.labels | map(.first += 10 | .last += 10)) |
  .observations[17] = (.observations[19] | .tick = 18) |
  .observations[18] = (.observations[19] | .tick = 19) |
  .labels[-2].last = 17 | .labels[-1].first = 18
' examples/attention.json |
  "$sk" call route_backtest |
  jq '{selected, training_winner:.holdout.training_winner,
       missed_pages:.holdout.score.missed_pages}'
```

Expect training winner 1, one missed page and `selected: null`. Sketchy scores only the earlier winner on the later interval. The episode state carries across the boundary. A failure never promotes the runner-up.

Use actual later observations for evaluation. Define both periods’ absolute budgets before testing. Put the boundary between labels. Each period needs full coverage, clean time and examples of both owner and page incidents. With no training winner there is no later score. After adjusting a rule, reserve another fresh interval.

## Replay a stream

```sh
(
  set -eu
  stage=$(mktemp -d "${TMPDIR:-/tmp}/sketchy.XXXXXXXX")
  trap 'rm -f "$stage/windows" "$stage/result"; rmdir "$stage"' EXIT
  "$sk" stream examples/stream-policy.json 2 4 < examples/stream.jsonl > "$stage/windows"
  "$sk" replay examples/stream-policy.json < "$stage/windows" > "$stage/result"
  jq -c '{tick, status, incident, transition}' "$stage/result"
)
```

A truncated file can produce valid early windows before failing. Keep finite output private until both commands succeed.

The arguments `2 4` mean two partitions and four expected windows. Tick 0 trains the baseline. At ticks 1 and 2, 20% of prices are missing. The [policy](stream-policy.json) requires two consecutive breaches, so the incident opens at tick 2. Tick 3 lacks a partition. The incident stays open because an incomplete window cannot prove recovery.

See the [Kafka reader](kafka.rs) for finite, uncompressed ranges on a trusted loopback broker or the [API guide](../docs/api.md) to run the same checks from an agent or job.
