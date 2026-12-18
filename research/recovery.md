# Should one healthy release clear an incident?

**Keep a single healthy release as the default.** Requiring two consecutive confirmations rescued five of five lost pages when an outage briefly looked healthy. On the same schedule, it also suppressed 20 of 40 distinct owner interventions. On a different stress case it suppressed five new, independently confirmed reader-impact pages. This setting changes who hears about a problem. It leaves the draft verdict alone.

The [earlier attention study](attention-study.md) found a false recovery failure while comparing 15 warning and paging age pairs. This follow-up keeps its generator, costs, labels and results intact. We tested the added `recovery_ticks` option on the same synthetic cases and two new variants. We simulated all publications and human messages.

## Follow one outage

A published pass with both incident and impact signals explicitly clear counts as healthy. With an open episode, `recovery_ticks: 2` waits for a second consecutive healthy observation before resolving. The first healthy tick never escalates. A relapse retains the old deadline and the fact that the episode may have paged already. Without an open episode, healthy ticks advance the verified cursor immediately.

Here is the first affected cycle of `false_recovery` with a warning at age two and a page at age three.

| Tick | Observation | One confirmation | Two confirmations |
|---|---|---|---|
| 13–14 | Source late | Warn at 14 | Warn at 14 |
| 15 | Apparently healthy during outage | Resolve | Keep open, no escalation |
| 16–17 | Source late again | Warn at 17, no page | Page at 16 |
| 18 | Healthy | Resolve | Wait for confirmation |
| 19 | Independent price fault | Notify owner | Suppress |
| 20 | Healthy | Resolve | Wait for confirmation |
| 21–22 | New price fault, then missing control | Notify owner at 21 | Suppress |
| 23–24 | Healthy twice | Resolve at 23 | Resolve at 24 |

Requiring two confirmations delayed isolated recoveries from tick 8 to 9 and 11 to 12. After the outage, it delayed resolution from 18 to 24, merging two later faults into the same episode. Delayed resolution has no direct cost in this study. Missed notices do.

## What changed across scenarios

Each row compares one confirmation with two, holding the warning at age two. Counts cover the second half of the schedule. Both page ages had the same owner and page miss counts in these rows. Scores use the illustrative points and hard budgets from the earlier study. An owner miss or a missed page breaches budget even if points decrease.

| Scenario | Owner misses | Page misses | Points at page age 3 | Points at page age 4 |
|---|---:|---:|---:|---:|
| Unchanged | 0 → 20 | 0 → 0 | 120 → 340 | 130 → 350 |
| Three benign late releases | 0 → 25 | 0 → 0 | 150 → 425 | 135 → 435 |
| False recovery | 0 → 20 | 5 → 0 | 390 → 345 | 395 → 350 |
| Repeated impact | 0 → 20 | 0 → 0 | 130 → 325 | 135 → 330 |
| Two distinct outages | 0 → 20 | 0 → 5 | 135 → 625 | 140 → 630 |
| Confirmed new harm at tick 24 | 0 → 20 | 0 → 5 | 145 → 640 | 155 → 650 |
| False recovery with separated faults | 0 → 0 | 5 → 0 | 390 → 125 | 395 → 130 |

**The same observations can require different decisions.** In five cycles of `repeated_impact`, readers report harm on 13 and 17 with one apparent recovery on 15. Two confirmations remove five repeat pages. In `distinct_impact`, those same observations describe separate incidents on 13–14 and 16–17. We changed only the labels and added five genuinely required pages to the cap. The router suppresses the second page five times. The external incident identity matters.

**Even confirmed harm can disappear.** In `verified_harm`, the original outage paged before tick 18. Ticks 18, 20 and 23 are isolated healthy observations. With two confirmations the episode still counts as paged at tick 24. A fresh reader-impact signal then generates no page. This is a missing interruption in the event stream, distinct from the scorer's conservative attribution of an actual page to a previous episode in `adjacent_harm`.

**A short gap can also create an extra page.** At page age four, `three_late` normally waits through the three held drafts at 3–5 and clears at 6. With two confirmations, the next rejected price at 7 inherits the prior age. It escalates instead of sending the needed owner notice. Five unrelated rejections therefore produce five unmatched pages.

**Spacing determines the tradeoff.** In `spaced_recovery` we inserted a second healthy release after 18 and 20 in each cycle of `false_recovery`. That makes 260 scheduled ticks instead of 240, with the same intervention obligations and budget. Two confirmations then catch all 40 owner cases and all 10 outages. This was the only second-half scenario where either two-confirmation policy met all limits.

Before enabling a longer confirmation period, replay separately adjudicated incidents with one healthy gap, genuine relapses, missed health evidence and closely spaced new faults. Record uncertainty as unknown. Keep independently managed incidents in separate schedules where practical. Counting healthy observations alone cannot identify root causes.

## Repeat the follow-up

From the repository root, use the Rust CLI with its default journal feature, Bash, jq and a complete qualification log. The first step below creates an accelerated log in an isolated Docker database. A previously captured 480-tick log can also be used.

```sh
set -o pipefail
cargo build --release --locked --bin sketchy --example qualification --example attention_study
schedule=$(mktemp)
target/release/examples/qualification > "$schedule"
bash integrations/pilot/recovery-study.sh "$schedule" |
  cmp - research/results/product/recovery.jsonl
```

The [script](../integrations/pilot/recovery-study.sh) first reproduces the earlier study byte for byte. It checks that the omitted setting and an explicit one give identical scores. For each of the 52 runs it verifies the event stream against two independent CLI journal writes with a process restart after tick 15 of cycle one. That restart lands during a provisional recovery in the affected cases. All 52 traces agreed with the in-memory preview. The temporary SQLite database is removed on exit.

The [results](results/product/recovery.jsonl) include the original training half, every earlier second-half case and the two new variants. Each has four records. The `first_cycle` events use cycle-relative ticks. The accelerated schedule contains repeated synthetic cycles. This study measures routing behavior under explicit assumptions and provides no production frequencies.
