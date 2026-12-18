# How a fast page misses five incidents

**A single apparent recovery can erase a deadline.** In five simulated outages lasting five scheduled releases each, the middle observation mistakenly reported complete recovery. The selected three-tick page policy sent two owner notices per outage and zero pages. The release gate and human interruption policy need separate tests.

## Reproduce the experiment

Use the [qualification harness](../examples/qualification.rs) to generate the schedule. This runs 480 synthetic PostgreSQL transactions in an isolated Docker container. The default mode skips the pauses. The Rust analysis itself only reads JSONL and never delivers messages. All commands run from the repository root.

```sh
schedule=$(mktemp)
cargo run --locked --release --example qualification > "$schedule"
cargo run --locked --release --example attention_study < "$schedule" |
  cmp - research/results/product/attention-study.json
```

The [study code](../examples/attention_study.rs) first checks all 480 tick numbers and injection names. It reconstructs the qualification harness's simulated publication on each pass and assumes no known active incident or confirmed reader harm. It replays the original warning at age two and page at age four, requiring agreement with every logged action including resolutions. The [result](results/product/attention-study.json) fingerprints a compact JSON array containing tick, case, verdict and action. Clock fields do not affect the analysis.

To inspect the exact input to the [route backtest](attention.md), substitute any scenario name from the table for `false_recovery`. Use `training` for the first 240 ticks. Every emitted request includes all 15 candidates.

```sh
cargo build --locked --release
target/release/examples/attention_study --request false_recovery < "$schedule" |
  target/release/sketchy call route_backtest |
  jq '{coverage,selected,selection_blockers}'
```

## Independent labels and an illustrative budget

One cycle contains 24 scheduled releases. Apply these owner expectations before considering the router's actions.

| Ticks in each cycle | Intervention the operator wants |
|---|---|
| 7, 10, 19 and 21 | A distinct same-tick owner notice for each injected price fault. These cover a swap, a bulk unit error, a unit error during a promotion and a single wrong order. |
| 13–17 | One page for this prolonged source outage, including its warning period. An owner warning alone cannot meet the obligation. |
| All other ticks | No new interruption. The isolated missing manifest at tick 5 and missing ledger at tick 22 should block release while awaiting a retry. The strict variant tests a different expectation. |

The first ten cycles select thresholds. At the boundary a verified release leaves no open episode. The remaining ten cycles evaluate the fixed choice. Each half has 40 owner incidents, 10 page incidents and 150 quiet ticks. Both halves repeat the same pattern. This split checks the harness and scoring rules. It cannot estimate production performance.

One proposed owner notice costs 1 point, a page costs 5, a missed owner case costs 12, a missed page costs 60 and each tick of matched delay costs 1. A resolution is free in this model. Each half allows zero misses, a longest matched delay of three ticks, at most 55 owner notices and at most 11 pages. This allows one warning for each outage and five additional notices. When stress tests add genuine obligations, the corresponding cap rises by that number. These assumptions illustrate one owner's preferences. They are not measured costs.

## What the search would choose

For each page age from two through six, test every positive warning age below it. The 15 policies use the same underlying router. Ages count scheduled ticks since the last verified healthy release. A rejection still alerts immediately, confirmed reader harm still pages immediately, and a page replaces an owner warning due on the same tick.

| Warn / page age | Owner notices | Pages | Misses | Worst matched delay | Points | Within budget |
|---|---:|---:|---:|---:|---:|---|
| 1 / 2 | 60 | 20 | 0 | 1 | 170 | No |
| **2 / 3** | **50** | **10** | **0** | **2** | **120** | **Yes** |
| 2 / 4 (original) | 50 | 10 | 0 | 3 | 130 | Yes |
| 3 / 4 | 50 | 10 | 0 | 3 | 130 | Yes |
| 3 / 5 | 50 | 10 | 0 | 4 | 140 | No |
| 3 / 6 | 50 | 0 | 10 | 0 | 650 | No |

Only the three marked policies fit. The selected 2 / 3 saves one tick per page compared with 2 / 4. On the unchanged second half, both catch 40 of 40 owner incidents and 10 of 10 required pages. A warning on each prolonged outage explains the ten additional owner notices. The 2 / 3 score is 50 for notices, 50 for pages and 20 for delay.

## Break the chosen policy

Each stress case starts from the same second half and alters only cycles 11, 13, 15, 17 and 19. These are counterfactual observations or changed labeling assumptions. All counts below score the locked 2 / 3 policy. The final column is a separate diagnostic count of feasible policies out of 15, including the chosen policy. No stress result changes the original selection.

| Case | Owner notices | Pages | Owner misses | Page misses | Unmatched pages | Points | Feasible |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unchanged` | 50 | 10 | 0 | 0 | 0 | 120 | 3 |
| `three_late` | 55 | 15 | 0 | 0 | 5 | 150 | 2 |
| `four_late` | 55 | 15 | 0 | 0 | 5 | 150 | 0 |
| `blind_monitor` | 55 | 15 | 0 | 0 | 5 | 150 | 0 |
| `strict_controls` | 50 | 10 | 10 | 0 | 0 | 240 | 0 |
| `false_recovery` | 55 | 5 | 0 | 5 | 0 | 390 | 0 |
| `repeated_impact` | 45 | 15 | 0 | 0 | 5 | 130 | 0 |
| `silent_harm` | 50 | 10 | 0 | 5 | 0 | 420 | 0 |
| `verified_harm` | 50 | 15 | 0 | 0 | 0 | 145 | 3 |
| `adjacent_harm` | 50 | 15 | 0 | 5 | 5 | 445 | 0 |

- **Late data.** Begin the missing manifest at tick 3 or 2 instead of 5. Both delays recover without help at 6. With three late releases, 2 / 4 and 3 / 4 stay within budget at 135 points each. The original 2 / 4 avoids five unnecessary pages. Four benign late releases are indistinguishable by age from the prolonged outage before the required page deadline.
- **Missing observability.** Keep successful publications at ticks 1–4 and set incident status to unknown. Then the manifest goes missing at 5. The router pages for lack of verified health despite healthy readers in this scenario. An owner who wants an interruption for an observability gap should label that need explicitly.
- **Strict controls.** Require separate owner notices for both missing controls at 5 and 22. Even warning at age one cannot detect both as distinct episodes. The previous rejection at 21 already opened an episode, so another owner message at 22 is suppressed.
- **False recovery.** At 15, insert a passing, published, apparently healthy observation inside a single five-tick outage. Each resulting two-tick run warns once and never pages under 2 / 3. Warning at one and paging at two causes repeat pages and also escalates the existing 21–22 incident. With independent harm confirmed at 13 and 17 (`repeated_impact`), 2 / 3 reaches every affected incident but sends a second page for each apparent recovery.
- **Unknown harm.** A one-tick reader failure on 24 is independently labeled as needing a page. With impact unknown, every tested policy misses it. With impact known at the time, all five additional cases page immediately. This paired scenario illustrates the value of an external consumer probe. It does not imply such a probe exists in the trial.
- **Attribution.** Move the confirmed harm to 8, just after the unrelated rejection on 7. A page actually appears at 8. The scorer refuses credit for an escalation of an older episode. The five additional misses here are attribution disagreements. Review their timelines before treating them as failures to notify.

## A useful check before tuning

If the middle release lacks independent health confirmation, represent uncertainty honestly. In this replay, changing only the five apparently healthy incident values to unknown preserves the open episodes. The locked policy then proposes 10 pages for 10 outages and costs 120 points again.

```sh
target/release/examples/attention_study --request false_recovery < "$schedule" |
  jq '(.observations[] | select(.reason=="apparent recovery") | .incident) = null' |
  target/release/sketchy call route_backtest | jq '.scores[2]'
```

A deliberately wrong healthy signal still resets the episode. A pilot should test its recovery evidence and interruptions during adjacent faults, count the cost of repeated alerts and obtain actual owner labels. The synthetic trials provide failure examples. The scores are neither production estimates nor permission to send notifications.
