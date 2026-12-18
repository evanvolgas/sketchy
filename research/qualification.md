# From a bad draft to a verified recovery

Two experiments exercised different parts of the system. Both used disposable local PostgreSQL 17 instances and deliberately injected problems. Neither delivered messages to people.

## Four hours of scheduled draft audits

The [Rust runner](../examples/qualification.rs) schedules one PostgreSQL transaction every 30 seconds. In each transaction it generates order lines, measures a control, changes the data, measures the draft and compares each line with the expected price. It rolls back the temporary data. A ledger error rejects a draft. Missing required evidence holds it. A histogram shift of at least five percentage points is advisory. The runner repeats the same reference twice to isolate comparison behavior. It establishes no seasonal baseline or production false-positive rate.

One cycle consists of 24 ticks. Successively larger drafts start at 10,000 rows and add 41 rows per cycle. The control deliberately permits a half-price promotion, but requires the correct discounted amount on every order. A single mispriced line during a promotion is still a violation. On a price swap the entire histogram stays unchanged. A separate single-order error is almost invisible to the histogram.

The routine simulates publication on a pass and no customer impact. One owner notice is proposed on a rejection or when the previous verified release is two ticks old. Escalation comes at age four. Recovery requires the next simulated healthy publication. A [second process](../integrations/pilot/recover.sh) records the same observations using a fresh CLI invocation for each delivery, tries every one twice, and attempts to change the reason on every twelfth tick. It checks the proposed route and last healthy tick against the in-memory preview. The first few observations were replayed after this follower came online.

| Completed hours | Drafts | Lines | Pass | Hold | Reject | Owner | Page | Resolve |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 120 | 1,209,840 | 65 | 35 | 20 | 25 | 5 | 25 |
| 2 | 240 | 2,444,280 | 130 | 70 | 40 | 50 | 10 | 50 |
| 3 | 360 | 3,703,320 | 195 | 105 | 60 | 75 | 15 | 75 |
| 4 | 480 | 4,986,960 | 260 | 140 | 80 | 100 | 20 | 100 |

The four-hour run began at 19:47:48 and finished at 23:47:48 UTC on December 17, 2026. Elapsed time was 14,400.121 seconds. Across the 480 scheduled starts the 95th percentile start lag was 7 ms and the largest was 32 ms. Work per tick took a median 133 ms, a 95th percentile 259 ms and a maximum 986 ms using nearest ranks. This includes generating the transaction, rolling it back and replaying the in-memory timeline. It does not measure production publication latency.

**Every exact retry was suppressed. All 40 conflicting deliveries were refused.** Pagination returned 200 transitions and then 20, with all 220 event IDs distinct and in the expected order. The [timed log](results/product/timed.jsonl) and [restarted journal](results/product/journal-timed.jsonl) matched a full independent replay with the updated build, excluding wall-clock fields and the live flag. The final journal cursor was 480 with no open episode. Replaying the attention, recovery and incident identity studies on the timed file reproduced their saved results byte for byte.

The schedule deliberately contains a high density of known faults. All 40 authorized half-price changes passed with warnings. Twenty single-order unit errors and twenty swaps produced **no shape warning**. Those forty drafts were rejected because of ledger disagreements. The 20 bulk unit errors and 20 faults during promotions each generated both a shape warning and a ledger rejection. The 140 holds comprised 20 missing manifests, 20 missing ledger results and 100 ticks inside late-source outages. The 20 proposed pages correspond to the 20 outages that each lasted five ticks. This confirms expected behavior on constructed examples. It cannot establish an alert rate, detection rate or savings for an actual owner.

## Ninety minutes with the guarded publisher

The [second harness](../integrations/pilot/cycle.sh) uses the newer read-only collector, the exact ledger join and an independently stamped close record. Each proposed revision contains 1,000 synthetic orders. The two preceding reference windows are generated controls. They are independent of previous verdicts. The harness runs an 18-tick sequence with a 30-second interval. It uses a warning age of two and a page age of three, with one healthy close required for resolution. The schedules are compressed for the lab.

For this experiment PostgreSQL really commits new reader heads. The synthetic administrator orchestrates separate roles in one test database. The Rust collector has its own read-only login. The publisher retries each commit. The test reads back the version, generation and row count through the consumer role, obtains a [publication identity](../integrations/pilot/visible.sql) as the observer, and passes it through `release_observation`. The journal receives each observation twice. A long-lived [MCP client](../examples/follow.rs) follows one record at a time, comparing every observation and event with the test log. A separate [HTTP check](../integrations/pilot/readback.sh) paginates the completed journal.

| Phase | Situation | Expected outcome |
|---|---|---|
| 1–3 | Clean, two prices swapped, corrected | Commit, reject, commit. One owner notice and recovery. |
| 4–6 | Stale control, open control, authorized discount | Hold twice, then commit. Warn on the second missed close and resolve. |
| 7–10 | Repeated wrong amount | Reject each time. One owner notice and one deadline page. |
| 11–13 | Two approvals revoked after passing, then a valid correction | Keep the previous head through both revocations. Resolve only on the actual correction. |
| 14–18 | Impact A reported twice, separate impact B, unknown health, clear | Commit eligible drafts. Propose two pages. The unknown health check cannot close the episode. |

The reader impact reports are injected, as are the delays and control versions. This exercise uses no dbt process. [The separate six-build rehearsal](../integrations/pilot/README.md) covers artifact checks and the dbt handoff. None of these runs tests a production cluster, disaster recovery, an external message provider or whether a team will act on the proposed notifications.

### Observed commits and alerts

From 21:50:59 to 23:20:59 UTC, ten cycles completed **180 distinct audits**. The gate passed 110, held 20 and rejected 50. Twenty of those passes were revoked before commit. The consumer saw exactly 90 new versions, ending at generation 91 from a starting head at generation 1. The 20 revoked attempts and all 70 nonpassing audits left the prior head unchanged. Each retry of a successful commit returned an acknowledgement without moving the generation.

The journal recorded 30 owner notices, 30 pages and 40 resolutions with distinct event IDs. Eighty scheduled observations were quiet. The logical distinction between one repeated reader incident and two independent ones came from the supplied source identity. An incorrect identity can [increase noise](impact.md). The [publisher log](results/product/cycle.jsonl) and [MCP observations](results/product/mcp.jsonl) matched at all 180 ticks. The client replayed three existing rows before following new records. After the run, all 14 HTTP pages of up to 13 entries each matched the complete observations and events. Repeating the MCP comparison with the final binary produced identical output.

The timed runners and their separate CLI and MCP processes continued through a restart of the development server. This was incidental and did not restart PostgreSQL. It does not test a database crash.

## Reproduce

From the project root with Docker running, Bash, Rust, jq, curl and OpenSSL available, use a private temporary directory. The four-hour harness uses `postgres:17`. The guarded pilot uses a pinned PostgreSQL image and random loopback credentials. Both remove their containers on exit. To run at wall-clock cadence, add `--live` to the qualification command and to the end of the cycle command, and use 180 in place of 18 in the follow command. The journal and MCP followers can also replay completed logs.

```sh
work=$(mktemp -d)
cargo build --locked --release --bin sketchy --example qualification --example follow --example attention_study
target/release/examples/qualification > "$work/timed.jsonl"
SKETCHY_BIN="$PWD/target/release/sketchy" bash integrations/pilot/recover.sh \
  "$work/timed.jsonl" "$work/schedule.db" 480 > "$work/retries.jsonl"
bash integrations/pilot/cycle.sh "$work/publisher"
bash integrations/pilot/follow.sh "$work/publisher" 18 > "$work/mcp.jsonl"
bash integrations/pilot/readback.sh "$work/publisher"
```

The [attention study](attention-study.md), [recovery comparison](recovery.md) and [reader incident test](impact.md) use this schedule with additional stress cases. Those counterfactuals deliberately change reader impact and recovery evidence. They report different outcomes from the scheduled trials.
