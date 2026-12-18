# What can still go wrong when Sketchy is right about the counts?

**Verdict on 2026-12-17.** Use the local Rust tools for investigation and shadow replay. Keep automatic notification off. The review found three ways to pass an apparent release gate even when every counted row is correct. A policy could win by observing less history, receive credit for an unrelated change or assign the right evidence to the wrong field. Changes during review now catch several of the original reproductions. Remaining risks are called out below. A lower threshold addresses none of those conditions.

The probes below used the local Rust CLI and its shared [operation dispatcher](../src/operations.rs). Line numbers identify the implementation at review time. The [design](architecture.md) describes additional controls that still require implementation. Severity estimates and engineering estimates below are review judgments.

## 1. High risk. Calibration can reward missing exposure

In an initial probe, three windows and a candidate requiring 500 training windows yielded a selected policy with zero observations scored, when the miss allowance covered the one labeled event. The revised [selection guard, lines 171–191](../src/calibration.rs#L171-L191) requires supported incident and background exposure. It also rejects unequal training contracts and disqualifies a policy when a labeled fault entered training.

**Original reproducer before these changes.** Use 100 rows per tick, no invalids, one bin below 1 containing all non-null prices, and a second bin containing zero. Give ticks 0–4 respectively 0, 30, 0, 70, 0 nulls. Mark only tick 3 harmful. Assume tick 1 is a scheduled redaction. For each candidate use period 1, minimum rows 10, one null-rate incident rule at 0.2, opening and closing after one tick. Charge 10 for a miss, 1 for a false opening, 0.1 per late or false-active tick and permit zero misses and zero false openings.

| Candidate | Training ticks | Scored background ticks | False openings | Hits | Cost |
|---|---|---:|---:|---:|---:|
| Train 3 | 0, 1, 2 | 1 | 0 | 1 | 0 |
| Train 1 | 0 | 1, 2, 4 | 1 | 1 | 1.1 |

The longer warmup won without ever being tested on the redaction. It also incorporated that redaction into its baseline. The [monitor, lines 208–230](../src/monitor.rs#L208-L230) has no admission veto for a known bad training window. For example, with training length two, 0%, 30%, 30%, 0% nulls and ticks 1–2 harmful, the second observation raises the reference to 15%. The following 30% window now falls below the 20-point threshold. I reproduced the miss. The revised selector excludes contaminated candidates, but a standalone replay can still learn the wrong baseline.

**Release check.** Freeze one reviewed training population, define common evaluation boundaries and replay each candidate on the same adjudicated horizon. Exclude known faults from training. Report support per actionable rule, including affected and clean intervals with no usable evidence. Require enough independent incidents and clean periods for each deployment decision. A single supported tick is a smoke check.

## 2. Critical risk. The alarm can be right for the wrong reason

The [scorer, lines 102–126](../src/calibration.rs#L102-L126) matches a new series opening anywhere inside the interval. Labels only carry first and last tick. An opening is evidence of time overlap.

**Reproducer.** Use the policy above with volume as the only rule. Row counts are 100, 175, 100. At tick 1 a planned sale increases volume, and an unrelated join drops 60 prices to null. The sale is harmless. Label tick 1 as the join incident. The volume policy earns one hit, no misses, no false openings and cost zero. Repeating the probe with zero nulls at tick 1 produces the same opening. The join failure contributed nothing to the alarm.

For controlled interventions require incremental detection relative to a matched clean replay, as in [the retail experiment](retail.md). For historical outcomes bind the label to a failure class and acceptable evidence, with an independent source of incidents discovered outside Sketchy. Record unknown cause separately. Do not present a temporal match count as proven recall of harmful defects.

A second probe started a null incident at tick 1 and introduced an urgent tail increase at tick 2 before recovery. The top-level transition is empty at tick 2 because the series remains active. The revised [per-rule transitions, lines 152–168](../src/monitor.rs#L152-L168) expose the second opening and first escalation. Consume those transitions if routing by failure family. The top-level calibration score still models one series opening. Counting every rule event as a fresh interruption would also be misleading. Replay the actual grouping and routing policy before estimating owner workload.

## 3. Critical risk. Reconciled totals can hide field swaps

Before the order check was added, I decoded two PostgreSQL fields with identical layouts except for the column name. Each had one cut at 1, independent series names and a shared total of 100. The row was `[100,40,0,60,0,0,0,100,0]`. Reversing the policy order while reusing the row moved all 40 nulls to the other field. Both calls succeeded with every field reconciled to 100.

The [batch decoder, lines 234–257](../src/sql.rs#L234-L257) receives positional values and the caller's current plan. The generated aliases identify positions. Even matching those aliases cannot detect substituting a different, equally wide policy at the same position. The [SQL tests](../tests/sql.rs) verify arithmetic, ordering under a correct plan and one-statement construction. This is a provenance failure outside those guarantees.

The revised [sql_batch operation, lines 182–204](../src/operations.rs#L182-L204) requires the original plan ID and rejects the order change. This digest binds the SQL and ordered policies. It does not attest that an echoed ID belongs to the returned row or the actual database execution. The low-level decoder still accepts positional values.

Have the trusted executor bind ordered series, layout, relation, tick, source revision and rendered SQL to an immutable request ID before execution. Decode against the stored request. Bind the database query receipt, result schema and independent closure receipt to that same ID. Reject a late response if the requested source revision has been superseded. Test this with two concurrent runs and exchanged results.

## 4. High risk. Input loss can appear as a successful run

The [stream finalizer, lines 195–204](../src/stream.rs#L195-L204) checks all started ticks closed. This command succeeded and produced ticks 0 and 1 while dropping the incident opening at tick 2.

```sh
set -o pipefail
head -n 9 examples/stream.jsonl | target/release/sketchy stream examples/stream-policy.json 2 |
  target/release/sketchy replay examples/stream-policy.json
```

The prefix is a valid stream in its own right. The revised [checked path, lines 218–262](../src/stream.rs#L218-L262) rejects the same prefix when given `stream examples/stream-policy.json 2 4`. Stage output until the command exits successfully because earlier rows are written before EOF validation. For finite runs check expected first and last tick and each partition's end offset against an independently supplied manifest before acting. The [Kafka example, lines 126–130](../examples/kafka.rs#L126-L130) checks tick count. For continuous input, the [separate coverage watchdog](architecture.md#4-decide-what-deserves-attention) must sense silence even when no further event arrives.

For CSV, the [reader, lines 70–84](../src/lib.rs#L70-L84) skipped blank lines in a one-column file. `x\n5\n\n\n\n\n6\n` produced 2 rows and zero nulls. Quoting the four empty records as `""` produced 6 rows and 4 nulls. Both yielded complete profiles. Require an unambiguous export convention and validate expected row counts. SQL empty strings and CSV empty fields also differ, as explained in [the SQL guide](sql.md).

## 5. High risk. A review rule can disable an incident rule

With minimum rows 10, two complete windows of 100 rows containing 95 nulls each, then an empty window, the original volume-only probe stayed insufficient throughout. The revised [training selector, lines 210–218](../src/monitor.rs#L210-L218) allows training from total rows when the rules only use volume, nulls or invalids. But adding a review-only shape rule makes the entire policy require ten valid prices again. Neither healthy window qualifies. The confirmed outage remains unscored.

Use independent series for volume and shape on nullable fields until training support is tracked per denominator. Independently enforce a minimum-row contract during warmup. Also test direction. With 100 reference rows then 35 and 175, two consecutive absolute volume deviations open an incident even though the second observation reverses direction. This matches the [absolute rule](../src/monitor.rs#L240-L249). A contract specifically about missing rows needs a signed decrease rule or upstream reconciliation.

## 6. Operational limits and recovery drill

- A 90-day hourly history needs 2,160 ticks. The [shared replay limit](../src/operations.rs#L167-L180) rejected this even in a two-bin probe of less than 300 KiB. With 168 slots and eight observations per slot, training consumes at least 1,344 ticks. Splitting the request into independent API calls discards the baseline and active incident state. Use one ordered CLI or library replay. Keep MCP results to a scoped explanation once checkpointed queries exist.
- At 03:00 a collector changes column order while a prior query retries. A silent partition also drops the last window. Check the request ID, snapshot, expected end tick and independent volume ledger together. Hold affected evidence, keep previous incidents open and send one coverage escalation through the independent route. Recover from a checkpoint before the first bad tick. Compare corrected and previous generations without dispatching old events. The [proposed recovery design](architecture.md#6-operate-without-a-frontend) requires an actual rehearsal, including failure of the control store and delivery after a lost acknowledgment.
- Rehearse the [10× workload](architecture.md#5-size-the-first-deployment) with one delayed query wave. At 250 seconds nominal completion against a 300-second target, a 60-second delay on the last required batch misses the deadline. A retry issuing a new snapshot can change field populations. Admit work only with enough time and scan budget left. Report overdue coverage instead of retrying silently.

## Smallest practical changes

Rough single-engineer estimates below exclude a new hosted service and external approvals.

| Weakness | First change | Effort | Operating and migration cost |
|---|---|---:|---|
| Unequal exposure | Set per-rule coverage requirements after equalizing training | 1–3 days | Re-run every calibration. More policies may remain unselected. |
| Wrong-cause matches | Record expected signal families and replay paired controls | 2–5 days | Adjudication becomes necessary. Old time-only labels retain limited evidentiary value. |
| Field swaps | Store and verify plan plus query and closure receipts at the executor | 3–7 days per executor | Adds a small ledger and rejects unbound historical results. |
| Truncated inputs | Require a bounded manifest on backfill jobs and schedule an independent watchdog | 2–4 days | New producer metadata and a separate coverage route. |
| Mixed support | Isolate volume and missingness from shape during training | 1–2 days for separate policies | Extra series and a replay before enabling. Batch their SQL. |
| Replay limits | Use ordered local replay, retaining summaries and final tick evidence | 1–2 days | Long runs move into a job with recorded inputs. Durable state requires separate work. |

Residual risks include simultaneous causes, rare failure classes without labels, weak references for new products and incorrect independent manifests. A successful transport test cannot rule these out. Preserve direct reconciliation for costly invariants and sample quiet periods for undetected failures.

## Retest at 15:28 UTC

`cargo build --locked --bin sketchy` and all 15 tests in `cargo test --locked --test core` passed. I repeated the initial probes against the rebuilt binary. Mixed training lengths and reordered batch policies were rejected. The contaminated candidate was unselected. The checked four-tick stream rejected the two-tick prefix after writing two lines. The volume-only outage opened. Adding shape review still prevented training. The original time-only calibration continued to give full credit for the coincident sale. These findings are a review snapshot before any later scoring extensions.

## Changes after review

The [calibration labels](../src/calibration.rs) can now carry an expected signal. A volume-only opening cannot earn credit for a null failure tagged with `"signal":"nulls"`. Untyped labels retain temporal matching. Even a typed match is an association. Use a paired control where possible. The [monitor](../src/monitor.rs) now trains row-based and conditional distribution references separately. A shape rule can no longer delay a volume alarm on mostly-null input. See [regression tests](../tests/core.rs). Budget for a second set of counters per seasonal slot for a policy with a distribution rule.
