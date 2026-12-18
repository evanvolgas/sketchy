# From an audit to a human interruption

Suppose the orders team publishes once an hour. At noon their last verified release is available to readers. A pipeline job writes a private draft each hour. Its collector supplies an expected row count, price histograms and independent checks such as unmatched payments. The Rust [release gate](wap.md) answers whether the exact draft is eligible. The owner decides what readers need, how long the previous release remains useful and what warrants waking someone up.

**Eligibility and attention are separate decisions.** A private draft can be broken while customers still have good data. Conversely, a perfect new draft can be sitting unpublished while readers see stale data.

## Try one broken release

From the project root, after building the binary, run the following command. It replays [six hourly observations](../examples/alerts.json). The [output](results/alerts.json) is a list of proposed messages with an episode ID, owner and route. The run has no external effects.

```sh
target/release/sketchy call alert_preview < examples/alerts.json
```

| Hour after noon | What the job knows | Proposed notification |
|---:|---|---|
| 1 | A partition is missing. The audit holds. | Quiet. The previous version is still within the agreed time. |
| 2 | Three payments have no matching order. The audit rejects. | Tell the commerce data owner once. |
| 3 | Same rejection. | Quiet. Keep the evidence in the incident timeline. |
| 4 | A correction passed. No receipt confirms it reached readers. | Page once. The four-hour deadline for a verified release has arrived. |
| 5 | The scheduled job is silent. | Keep the incident open. No repeated page. |
| 6 | A passing publication is confirmed, the monitor is healthy and impact has cleared. | Resolve the original incident. |

At hour two the proposed message is “orders — Investigate before the publication deadline. Three payments have no matching order.” The [release example](../examples/wap/release.json) provides the corresponding failed check. These facts are supplied by the caller. Changing a single input, such as confirming reader impact at hour one, can change the first action to an immediate page.

## Keep and evaluate a timeline

The [local journal](journal.md) records decisions transactionally and suppresses exact retries across restarts. Use the [routing backtest](attention.md) to estimate the cost of pages, missed obligations and delay on adjudicated data. No external delivery is included.

## Wiring the pieces

1. **Write.** Stage a new immutable dataset under the job's existing isolation mechanism. Keep the previous good version visible.
2. **Audit.** Collect counts and checks against those exact versions. Run `gate` or `gate release`. A pass can include a review warning. A hold means evidence is missing or the configured risk requires review. A reject means an explicit requirement failed. Both hold and reject exit nonzero. Do not promote on a timeout, tool error or any other failed execution.
3. **Publish.** The trusted publisher commits conditionally only after a passing audit and a fresh identity check. It records a receipt. An orchestrator records a failed publish separately from a failed audit. A missing draft or a stopped job must still generate a scheduled observation via a separate watchdog.
4. **Monitor.** Feed only verified history into a separate series monitor. Supply `incident` from active incident rules on supported windows. Supply null when the evidence is unknown. A single unusual shape can remain visible for review. For urgent signals the policy can bypass persistence. See [training, recovery and gaps](prototype.md).
5. **Preview.** Supply independent `impact_confirmed` evidence about readers. Use `published:true` only for a passing, newly visible release. The example's thresholds of three and four hours are illustrative. An owner event is proposed on the first reject, active monitor incident or warning age. Confirmed impact or reaching page age takes priority. A verified healthy publication resets the clock only when both incident and impact are explicitly false. The clock measures time since verified health, which can include missing verification. Failure to verify does not prove reader harm.

The [preview implementation](../src/alerts.rs) groups one failure family and one schedule per dataset and owner. It starts immediately after a known good tick and requires a continuous timeline. It cannot infer elapsed time after the last input. A second independent issue can be masked by an open episode. Split independent impact contracts, preserve all contributing evidence and separately measure the consequences of grouping.

There is **no scheduler, Slack client, PagerDuty client or automatic delivery** in this binary. To implement delivery, a trusted coordinator would persist the timeline, gate policy version, cursor and delivery receipts. Deduplicate on the complete event ID, which includes the transition tick. A single episode can have distinct reader-impact pages. Replaying history must never resend old notifications. [Proposed production design](architecture.md) covers crash recovery, delivery and revocation. Review [monitor openings](hybrid.md), [wrongly held releases](holds.md) and actual proposed interruptions separately before enabling any route.

## When a recovery might be temporary

An optional `recovery_ticks` value defaults to one. Set it to two to require two consecutive confirmed healthy releases **after an episode has opened**. A provisional recovery keeps the episode open and does not trigger another message. A relapse or unknown health resets the confirmation streak. The next unhealthy tick is judged against the original last-good tick. Ordinary healthy publication outside an episode updates freshness immediately. A current streak appears as `recovery_progress` in the preview and persisted state when positive.

This option can prevent a false recovery from resetting the page deadline. It can also merge separate failures or cause an escalation after one genuinely healthy release. It cannot protect a clock that reset before any episode opened. Test it by adding `recovery_ticks` to individual candidates in [the interruption backtest](attention.md). The [false recovery study](attention-study.md) demonstrates why a truthful unknown health check matters. Each change to a durable routing policy requires a new schedule name.

## Distinguish a new reader problem from a repeated report

If a trusted incident source already identifies distinct reader problems, supply `impact_generation` with `impact_confirmed:true`. Use the same positive number for every report of the same problem. Increase it only on the first report of separate confirmed harm. The first numbered impact can generate a page even if the episode already paged on a deadline. Use it consistently from the first observation of harm. A lower number within an open episode is an error. A full recovery clears the cursor. Prefer globally increasing numbers so replays with different recovery settings stay valid.

The [identity experiment](impact.md) found that using the report tick as the generation tripled proposed pages on sustained harm. Draft IDs, retries and changing error strings are unsuitable identities. Omit the field if independent impact identity is unavailable. The default remains one page per episode. This option changes routing only. A journal may record multiple distinct pages with the same episode start. It still proposes one resolution for the schedule.
