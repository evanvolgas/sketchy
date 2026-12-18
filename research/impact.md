# Can a second reader incident get through?

**Yes, if the source can distinguish a new incident from another report.** With two healthy confirmations required to resolve, a trusted `impact_generation` restored five suppressed pages in each of two synthetic stress cases. Giving every report a new number tripled the proposed pages during continuous harm. The longer recovery setting still missed 20 independent owner notices on those schedules.

This follow-up reuses the [recovery study](recovery.md) and [original labels](attention-study.md). The [replay](../integrations/pilot/impact-study.sh) covers both page ages 3 and 4, warning age 2 and recovery lengths 1 and 2. Each row below represents 240 scheduled ticks with five affected cycles. Both page ages gave identical page counts.

| Scenario with recovery length 2 | Pages needed | Without a generation | With incident identity |
|---|---:|---:|---:|
| New harm at tick 24 after an earlier deadline page | 15 | 10 | 15 |
| Distinct reader outages at 13 and 17 | 15 | 10 | 15 with increasing numbers |
| Same outage at 13 and 17 | 10 | 10 | 10 with a shared number |
| Confirmed harm just after an unrelated rejection | 15 | 15 | 15 |

The last row changes attribution only. The page at tick 8 had already occurred in an episode opened on 7. An explicit reader identity let the scorer credit five such pages to their later incidents. It checks the label interval and page route but cannot verify that a supplied number actually belongs to that incident.

## How identities can increase noise

- **Per-report numbers.** For five outages with confirmed harm at every tick from 13 through 17, a stable number produced 10 pages across the schedule. A new number on every report produced 30. Both recovery settings had the same result.
- **A number arriving late.** Paging anonymously on 13 and first supplying the number on 14 led to 15 pages. The router treats the first positive generation as evidence of a separate incident even if an anonymous page already went out.
- **A false recovery.** With one confirmation, the apparent recovery on 15 cleared the earlier identity. Reporting the same number at 17 still produced a second page in each affected cycle. With two confirmations, reusing the same number for genuinely different incidents suppressed five required pages.

Use a positive number from an independent incident source only with confirmed reader harm. Supply it consistently from the first report. Advance it for distinct incidents, keeping it stable for repeat observations. A decrease within an open episode invalidates the request. The script verifies that resetting from 2 to 1 across a single healthy tick passes with one required confirmation but aborts the whole comparison when a two-confirmation candidate is added. A monotonically increasing sequence across recoveries avoids that ambiguity. Leave the field absent when identity is unknown.

## Reproduce

Build the release CLI and the `attention_study` example with default features. From the repository root, check the complete timed log or substitute the accelerated qualification log.

```sh
set -o pipefail && bash integrations/pilot/impact-study.sh research/results/product/timed.jsonl | cmp - research/results/product/impact.jsonl
```

All [56 traces](results/product/impact.jsonl) matched journal writes restarted after tick 15. The script compares the older controls to their saved scores. The new continuous-harm case varies only the incident reporting pattern. The results record proposed pages and simulated releases. No notifications were delivered.
