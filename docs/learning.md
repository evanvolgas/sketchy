# Learn when a change deserves attention

Give Sketchy counts from consecutive, finished windows. It looks for repeating patterns, measures everyday variation and proposes thresholds for one series. A window is one scheduled period, such as an hour or a day. One tick identifies that period.

If you only have two exports, [compare them directly](../examples/README.md#compare-your-own-files). For a first fit, start with at least 48 consecutive windows. Use at least 84 daily windows if you want Sketchy to discover a weekly cycle.

**Shadow only.** A recommendation lets you try a policy on later windows. It sends no messages, changes no publishing rules and never relaxes business requirements such as zero duplicate keys.

| Question | What to read in the result |
|---|---|
| Did it find a repeating pattern? | `period` is the number of windows in a cycle. For daily data, 7 means a week. |
| Can I try the rules? | `status: shadow` gives you a policy and reference. For `abstain`, read `blockers`. |
| Would I have missed something? | `holdout.missed` counts missed known failures in the final test. `holdout.synthetic` reports injected failures separately. |
| How much attention would this cost? | Check both `unmatched_opens` and `background_active_ticks` in `holdout`. A single opening can keep a team busy for days. |

## Try 140 days of orders

Run the blocks in order in Bash or zsh from the repository root with Rust and jq. The CSV example also uses awk.

```sh
set -o pipefail
cargo build --locked --release
sk=./target/release/sketchy
"$sk" demo learn
work=$(mktemp -d "${TMPDIR:-/tmp}/sketchy.XXXXXXXX")
"$sk" demo learn --request > "$work/history.json"
"$sk" call learn < "$work/history.json" > "$work/fit.json"
jq '{status, period, budget, blockers, evidence_limits, rules: .policy.rules}' "$work/fit.json"
```

The demo includes two known missing-price failures. Sketchy finds the seven-day pattern, learns from 70 days and tunes against the next 35. On the last 35 days it catches the second failure and opens no unrelated incident. A single known failure gives little evidence about future misses.

Now check what the same policy missed. Each simulated failure below lasts just one day. Pick the largest tested change for each signal.

```sh
jq '.holdout | {matched, missed, unmatched_opens, background_active_ticks,
  probes: (.synthetic | map(select(.duration == 1)) | group_by(.signal)
    | map(max_by(.change) | {signal, change, tested, missed}))}' "$work/fit.json"
```

Even at those sizes, the policy misses 2 of 34 missing-price probes, 4 of 68 distribution shifts and 4 of 68 volume changes. One background day has an open incident despite zero unrelated openings. Count both interruptions and time spent investigating. Keep simulated results separate from the one labeled failure.

Try removing the evidence for the second failure by making day 118 look ordinary. Keep its label so the evaluator knows a real failure went undetected.

```sh
jq '.history[118] = .history[111]' "$work/history.json" |
  "$sk" call learn | jq '{status, blockers, missed: .holdout.missed, policy}'
```

Expect `abstain`, one missed event and a null policy. The final test can veto a choice. Sketchy never uses that result to pick another candidate.

## Score the next day

Continue with the original fit. On day 140, 300 of 1,200 orders have no price.

```sh
jq -e 'select(.status == "shadow") | {policy, reference,
  windows: [{series: .policy.series, layout: .policy.layout, tick: 140,
    complete: true, bins: [600, 300], nulls: 300, invalid: 0}]}' \
  "$work/fit.json" > "$work/day.json"
"$sk" call shadow < "$work/day.json" > "$work/scored.json"
jq '{openings, incident, signals: .decisions[0].signals}' "$work/scored.json"
```

Expect one incident. Save `next_reference` as the next call’s `reference`, with the same policy. It carries the frozen counts, last tick and detection state. Submit consecutive ticks. Represent a missing window with `complete: false` and a correctly sized count vector. The digest catches accidental mix-ups. Store checkpoints securely and atomically in your job.

### Would an empty day open the same incident?

A confirmed empty file and a missing delivery require different evidence. Start both from the same checkpoint.

```sh
for final in true false; do
  jq --argjson final "$final" '
    .windows[0] += {complete:$final, bins:[0,0], nulls:0}
  ' "$work/day.json" | "$sk" call shadow |
    jq '.decisions[0] | {status, incident, breached:[.signals[] | select(.breached) | .signal]}'
done
```

When the source confirms zero rows, volume falls by 100% and opens an incident. Missing-value rates and price distributions have no support. With no final delivery, Sketchy reports `incomplete` and cannot measure volume either. Have your scheduler report missed deadlines independently.

### Did the original alert catch the failure?

After a human has reviewed the **entire** batch, replay it from its original checkpoint with the known incident intervals.

```sh
jq '.feedback = {incidents: [{first: 140, last: 140, signal: "nulls"}]}' "$work/day.json" |
  "$sk" call shadow | jq .review
```

Expect one match. The review covers just this batch. `full_budget_span` requires a continuous run long enough to test the budget with every signal supported. Here one day cannot test a 30-day budget. Check `unsupported_ticks` and `blockers` even when the cost is zero. Check `outcomes` for each labeled failure. A signal can cross its limit (`first_breach`) and open its own rule (`first_rule_opening`) during an ongoing incident. It earns credit at `detected_at` only if it opens a fresh series incident. A null timestamp means the event was missed. `supported_ticks` shows whether the target signal could be measured. Feedback leaves decisions unchanged. To revise the policy, run `learn` again with reviewed history and test on fresh data. Keep the previous model until you approve a replacement.

## Keep the checkpoint between jobs

For a recurring job on one machine, use a named SQLite watch. Continue the example above with the original fit and the same next day.

```sh
db="$work/orders.sqlite"
"$sk" watch init "$db" orders.price < "$work/fit.json"
jq '{windows}' "$work/day.json" > "$work/batch.json"
"$sk" watch append "$db" orders.price < "$work/batch.json" | jq '{inserted, openings}'
"$sk" watch append "$db" orders.price < "$work/batch.json" | jq '{inserted, openings}'
echo '{"name":"orders.price"}' | "$sk" watch read "$db"
```

The first append inserts one decision and opens one incident. The retry inserts zero and opens zero. A retry may overlap the beginning of a new batch. Each repeated tick must match exactly. New ticks must continue without gaps. A conflict rolls back the entire batch. Initializing again with the same fit keeps the current checkpoint. Use a new name for a new fit.

Read the last 30 decisions by name or specify an inclusive range of up to 2,048 stored ticks. To measure misses and unnecessary openings across batches, review the whole range and include the incidents. An explicit empty array means you confirmed the entire interval was clean.

```sh
echo '{"name":"orders.price","first":140,"last":140,
  "incidents":[{"first":140,"last":140,"signal":"nulls"}]}' |
  "$sk" watch read "$db" | jq .review
```

The review uses the original decisions, budget and costs. It never writes labels or retrains. Choose an interval long enough to include the events and the budget span. Store the file privately. It contains the frozen model, a fingerprint per input and per-tick measurements. Disk use grows with history. Use signed 64-bit nonnegative ticks. See [read-only access from MCP and HTTP](api.md#shadow-history).

## Can the average hide a burst of alerts?

Suppose three scheduled promotions change which prices sell. The owner verified every order was correct. Replay 60 clean days in two jobs. Each promotion moves 200 orders into the higher price bucket.

```sh
"$sk" watch init "$db" orders.promos < "$work/fit.json"
for first in 140 170; do
  jq --argjson start "$first" '. as $h | {windows: [
    range($start; $start + 30) as $t |
    $h.history[70 + ($t % 7)] + {series: $h.series, layout: $h.layout, tick: $t, complete: true}
    | if ($t == 161 or $t == 168 or $t == 175)
      then .bins[0] -= 200 | .bins[1] += 200 else . end
  ]}' "$work/history.json" | "$sk" watch append "$db" orders.promos | jq .openings
done
echo '{"name":"orders.promos","first":140,"last":199,"incidents":[]}' |
  "$sk" watch read "$db" | jq '.review | {unmatched_opens, peak_unmatched_opens, blockers}'
```

The first job opens two incidents and the second opens one. Each job looks fine on its own. The average is 1.5 per 30 days, but days 161, 168 and 175 fall within a single 30-day span. The combined review reports `peak_unmatched_opens: 3` and `interruption_budget_exceeded`.

Keep the policy in shadow while investigating. Check legitimate sales separately from known failures. If a policy stays too noisy or Sketchy abstains, keep independent release checks in place and track which failures would have no detector. A quiet interval alone gives no evidence of sensitivity.

### How long did incidents stay open?

Ask for the saved decisions again. The sample counts time with an active incident as a proxy for attention. It cannot measure actual staff time.

```sh
printf '%s\n' '{"name":"orders.promos","first":140,"last":199}' |
  "$sk" watch read "$db" |
  jq '{flagged:[.entries[] | select(.status=="review") | .tick],
       active:[.entries[] | select(.incident) | .tick]}'
```

There are three flagged days and six active days. At tick 162 the price rule is back within limits, but the incident opened at 161 still awaits [confirmation of recovery](faq.md#why-is-an-incident-still-open-when-the-status-says-within-limits). A detector review, an active incident and a proposed page answer different questions.

## Resume a partitioned stream

Use a separate watch for the same orders example. Two partitions each report 600 rows on day 140. A partition sends disjoint counts and then a watermark confirming its final row count. Run each call in a separate process.

```sh
"$sk" watch init "$db" orders.feed < "$work/fit.json"
for partition in 0 1; do
  jq -n --argjson p "$partition" '{
    series: "orders.price", layout: {column: "price", cuts: [10]},
    tick: 140, partition: $p
  } as $base | {partitions: 2, frames: [
    ($base + {offset: 0, payload: {batch: {bins: [300,150], nulls: 150, invalid: 0}}}),
    ($base + {offset: 1, payload: {watermark: {rows: 600}}})
  ]}' | "$sk" watch ingest "$db" orders.feed | jq '{inserted, openings, stream}'
done
```

The first call leaves one pending day. The second finalizes it and opens one shadow incident. The transaction saves partial counts, recent frame fingerprints, logical offsets, any decisions and the checkpoint together. Once a watch accepts frames, keep using `ingest` with the same partition count. Use `watch read` to recover `stream.next_offsets` and `stream.next_tick`.

- Use 1–256 partitions. Number envelopes from zero per partition, including control messages. Begin at the first tick after the checkpoint. Use up to 2,048 frames per call. Both incoming batches and finalized windows are limited to 100,000 bins per call. Keep skew under 128 ticks.
- Send `"payload":"missing"` if a partition cannot certify coverage. An incomplete tick cannot prove recovery. The job must set its own deadline for missing watermarks.
- Check `accepted_frames` and `replayed_frames`. You can resend the last batch that advanced the offsets. Keep the same frames in the same order within each partition. Partitions can interleave differently. For partial retries, Sketchy can verify only the eight most recent envelopes per partition. Keep the source-side mapping between these logical offsets and broker positions. Acknowledge the source only after a successful commit.

## Would a refit hide a failure?

A new baseline might treat a recurring error as ordinary. Simulate that by moving 12 low-priced orders into the missing bucket every day of the original history. Then give both fits the same future day with 12 missing prices. An independent check confirmed this was a failure.

```sh
jq '.history |= map(.bins[0] -= 12 | .nulls += 12)' "$work/history.json" |
  "$sk" call learn > "$work/refit.json"
jq -n --slurpfile a "$work/fit.json" --slurpfile b "$work/refit.json" '{
  current: ($a[0] | {policy, reference}),
  candidate: ($b[0] | {policy, reference}),
  windows: [{series: $a[0].policy.series, layout: $a[0].policy.layout,
    tick: 140, complete: true, bins: [708,480], nulls: 12, invalid: 0}],
  feedback: {incidents: [{first: 140, last: 140, signal: "nulls"}]}}' |
  "$sk" call shadow_trial | jq '{incident_changes, review_diagnostics, cost_change, evidence_limits}'
```

Expect `newly_missed: [140]`. The candidate missed a failure the original caught. One day says nothing about clean weeks. A real comparison needs independently reviewed future data. Include promotions, late deliveries and quiet periods.

- Align the checkpoints first. Advance an older fit with `shadow` through the end of the newer fit’s history. Use one series, layout, set of signals and review budget.
- `incident_changes` lists incident start ticks. Negative `cost_change` means the candidate cost less on this interval. Check newly missed events and each policy’s blockers even if total cost improved.
- `review_diagnostics` groups each policy’s missed incidents by start tick. `no_support` means the target was never measurable. `no_breach` means there was some evidence but no threshold crossing. `breach_without_rule_opening` includes changes that did not persist long enough. `rule_opened_during_incident` means an existing incident absorbed the new symptom.
- `active_over_ten_percent` flags a policy that spent over 10% of owner-confirmed clean time in an incident. It is null without clean ticks. This is the same check used in fitting. During comparison it is a warning only.
- `clean_time` compares only confirmed clean ticks with every signal supported on both sides. Quiet ticks had neither an active incident nor a review. A negative `quiet_change` means more interruptions or reviews.
- To compare stored decisions, give `watch read` a `compare_to` watch name alongside `name`, `first`, `last` and `incidents`. Sketchy checks the stored input fingerprints and uses the first watch’s costs and budget for both.

Neither comparison changes a policy. The rolling interruption count starts at the first reviewed tick. Recheck the full interval across batch boundaries to find bursts spanning two batches.

## Use your own data

- **Numeric CSV** — Run `"$sk" learn-csv orders.price day price orders.csv`. Use a header and sort by consecutive unsigned integer days. Each row is one order. The command picks quantile boundaries from the first half only. An optional final JSON file supplies settings such as `{"budget_ticks":24,"max_false_opens":1}`. Limits are one million rows and 64 MiB.
- **Warehouse** — Use [sql_history](api.md#warehouse-history) for a grouped query. The decoded counts go directly into `learn`.
- **Stream or existing profiles** — Preserve a single series and layout. Supply `history` with one object per tick containing `tick`, `bins`, `nulls` and `invalid`. Omitting every tick numbers them from zero. Use small sequential IDs or a lossless JSON parser. JavaScript numbers can lose tick precision above 9,007,199,254,740,991. Inspect `"$sk" tools learn` for the schema.

Use 48–2,048 windows and at most 100,000 histogram cells. Keep the first half trustworthy and representative. Each training window needs 100 rows by default, including 100 valid values for shape or tail. Provide more history for long cycles. Daily data needs at least 84 days to discover a weekly pattern.

### From a CSV to the next decision

Try this in a fresh shell at the repository root after building Sketchy. The fixture has 140 days of orders. Weekends are quieter and up to two prices are missing each day.

```sh
sk=./target/release/sketchy
csv_dir=$(mktemp -d "${TMPDIR:-/tmp}/sketchy.XXXXXXXX")
awk 'BEGIN {
  print "day,price"
  for (d=0; d<140; d++) {
    n=(d%7<5 ? 180 : 120) + (7*d)%11
    for (i=0; i<n; i++) print d "," (i<d%3 ? "" : 5+(7*i+d)%20)
  }
}' > "$csv_dir/history.csv"
"$sk" learn-csv orders.price day price "$csv_dir/history.csv" > "$csv_dir/fit.json"
jq '{status,period,through_tick,blockers,evidence_limits}' "$csv_dir/fit.json"
```

Expect `shadow`, a weekly cycle and `through_tick: 139`. There are **no incident labels**. Zero missed labels says nothing about how many real failures this policy would have caught. If your own fit abstains, inspect `blockers` before continuing.

Compare four versions of the next Monday. Each has 180 orders and starts with the same frozen reference. Only the number of missing prices changes.

```sh
set -o pipefail
jq -e 'select(.status=="shadow" and .through_tick==139) | .policy' "$csv_dir/fit.json" > "$csv_dir/policy.json"
for missing in 0 2 3 36; do
  awk -v lost="$missing" 'BEGIN {
    print "order,price"
    for (i=0; i<180; i++) print i "," (i<lost ? "" : 5+(7*i)%20)
  }' > "$csv_dir/day.csv"
  "$sk" profile "$csv_dir/policy.json" 140 "$csv_dir/day.csv" > "$csv_dir/window.json"
  jq --slurpfile w "$csv_dir/window.json" '
    if ($w|length)==1 and ($w[0] | (.bins|add)+.nulls+.invalid)==180
    then {policy,reference,windows:$w}
    else error("expected one complete day of 180 rows") end
  ' "$csv_dir/fit.json" |
    "$sk" call shadow |
    jq -c --argjson missing "$missing" '
      .openings as $openings | .decisions[0].signals[] | select(.signal=="nulls") |
      {missing, change_pp:(100*.value), limit_pp:(100*.threshold), breached, openings:$openings}'
done
```

The learned limit is a **rise of 1.12 percentage points** above the historical Monday missing rate of about 0.49%. The limit applies to the change in rate. It does not specify a fixed number of orders.

| Missing prices | Missing rate | Change from typical Monday | New incidents |
|---|---|---|---|
| 0 | 0.00% | −0.49 points | 0 |
| 2 | 1.11% | +0.62 points | 0 |
| 3 | 1.67% | +1.18 points | 1 |
| 36 | 20.00% | +19.51 points | 1 |

Values are rounded for display. With this history and order count the third missing price triggers a review. If even one missing price is unacceptable, require `max_nulls: 0` in the [release contract](../examples/wap/audit.json).

For your own files, change the series and column names, and supply exactly **one complete period** to `profile`. It assigns every record to the tick you give it. Verify the count against the source before scoring. Keep the returned checkpoint only for the version you actually observed.

**CSV format.** Use comma-separated UTF-8 with one header. A leading UTF-8 byte-order marker is accepted. Quote fields that contain a comma, quote or line break. Double a quote inside a quoted field. Blank lines are skipped. For a one-column record with a missing value, write `""`. A malformed quote anywhere in the file stops the operation, including in a notes column. This catches one way rows can disappear. A cleanly truncated file can still parse, so verify each delivery against an independent row count.

## How the choice works

1. **Find a cycle.** Sketchy tests periods up to 168 ticks with at least six cycles in the first half. A repeating pattern must halve prediction error for a signal in both validation blocks. Otherwise it uses one baseline. Set `period` to override discovery.
2. **Estimate noise.** It pools complete cycles from the first half by seasonal position. It compares each training window with its peers, excluding itself. These differences and the tuning background estimate a typical change and its spread per signal. The baseline stays fixed. If typical traffic varies by more than twofold across the cycle, quieter positions get more room for sampling noise on distribution and rate checks. Volume keeps a single relative limit.
3. **Compare rules.** Sketchy tries thresholds together and then refines each signal. It tests opening after one, two or three breaches, with an urgent override for large spikes. Two clear windows close an incident. It ranks eligible policies by labeled misses and then cost, including delays, time in a false incident and sensitivity to injected faults.
4. **Check later data.** The last quarter uses fresh windows and different fault sizes. Inspect `holdout.synthetic` for misses by signal, size and duration. A simulated failure earns credit only for a fresh opening caused by that signal while the original path stays quiet through detection. Trials are spread across seasonal positions. The largest simulated change is attempted at every eligible start, even during recovery. At each selected start Sketchy tries both an increase and a decrease for volume, both ends of a numeric distribution for shape, or up to two distinct category shifts. Each testable combination of signal, size and duration gets equal weight within its group. Among policies tied on primary cost, Sketchy favors fewer background ticks under review without an active incident. If still tied, it prefers lower `sensitivity_cost` on small changes marked `sensitivity_check`. Check `tested_phases` to see how many they reached. Skipped means the change could not be represented.

The example defaults allow two unmatched openings per rolling 30 ticks and zero missed labeled incidents. A miss costs 50, an unmatched opening 1, and each tick of delay or false activity 0.25. The learner also declines policies that stay active for over 10% of background time, lack enough evidence, or miss over 20% of the largest testable injected shifts for any signal. Both tuning and holdout need at least eight background ticks with every signal supported, coverage of every seasonal position and joint support on at least 90% of background ticks. These are experimental safeguards. A proposal can still carry `no_full_supported_budget_span` in `evidence_limits` if gaps break up the final test. Collect a continuous stretch of shadow data before judging the interruption budget.

### Read the numbers

A rule with `phase_scale` multiplies both limits by the entry at `tick % period`. The multiplier is the square root of median seasonal support divided by that position’s support, bounded to 0.25–4. This uses frozen training counts. A missing batch cannot raise its own limit. The decision shows the effective threshold for that day. The reported noise statistics use changes divided by the multiplier.

A `review_hint` highlights one isolated change that may have raised its own threshold during unreviewed tuning. Check the source for `first` through `last` around peak `tick`. It must return to baseline and reach at least twice the larger of ordinary training variation, one row and the strongest change elsewhere in tuning, with no nearby incident opening. A promotion could do that too. This clue never changes a decision. It can miss repeated or unresolved problems.

Omit `incidents` for unreviewed history. Sketchy then charges all openings to the budget and cannot estimate real misses. If you provide intervals, review all remaining ticks as clean. Intervals must be ordered, disjoint, outside the trusted half and entirely within tuning or the final test. The budget applies to one series. Many series can still overwhelm one team. Check [routing costs](../examples/README.md#decide-when-to-interrupt-someone) separately before connecting delivery.
