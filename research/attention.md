# What would interrupt the on-call team?

A private draft can fail several times while customers keep reading a healthy release. A single incident can generate an owner message, a page and a recovery update. To budget human attention, replay the messages that would actually go out. The [Rust backtest](../src/attention.rs) uses the [same transition function](../src/alerts.rs) as the [alert preview](alerts.md) for every scheduled tick. It sends nothing.

## Try the ten-tick example

Run from the repository root after building the CLI. The same input works for MCP tool `route_backtest` and HTTP endpoint `POST /v1/route_backtest`.

```sh
cargo build --locked
target/debug/sketchy call route_backtest < examples/attention.json
```

In the [example](../examples/attention.json), the first late partition recovers on its own. An owner should intervene during ticks 3–4. A different outage during ticks 6–9 warrants a page. The five limits allow zero misses, zero missed pages, at most two owner notices, one page, and at most two ticks of delay per match. These are illustrative costs and budgets for this timeline.

| Warn after | Page after | Owner notices | Pages | Misses | Longest matched delay | Cost | Why excluded |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2 | 3 | 2 | 0 | 1 | 14 | Too many owner notices and pages |
| 2 | 3 | 2 | 1 | 0 | 2 | 10 | Within budget |
| 3 | 5 | 1 | 0 | 2 | 0 | 73 | Missed both incidents |
| 2 | 4 | 2 | 1 | 0 | 3 | 11 | Page arrived too late |

The selected index is **1**, counting from zero in the input array. This policy proposes owner notices on ticks 4 and 7, pages on tick 8 and closes episodes on ticks 5 and 10. Its matched delays sum to three. The two owner notices cost one each, the page costs five and each tick of delay costs one.

Now give the team zero page budget. Run this variation with jq.

```sh
jq '.budgets.max_pages = 0' examples/attention.json |
  target/debug/sketchy call route_backtest |
  jq '{selected,selection_blockers}'
```

The result is `selected: null` with blocker `no_candidate_within_budget`. No tested policy can both catch the required page and send zero pages. The operation never relaxes a budget to return a winner.

## Build a defensible timeline

1. Choose one dataset, one owner and one publication cadence. Begin at a known healthy release without an open episode. The next observation must be exactly one tick after `last_good_tick`. Include missing jobs as observations with `published: false`. Unknown incident or impact evidence stays null. Use only facts the orchestrator knew at that time. In particular, supplying a retrospective incident label as `impact_confirmed` would make the replay page on information it never had.
2. Independently label the time when an intervention would have been useful. Use sorted, disjoint, inclusive `first` and `last` ticks. Mark verified quiet periods `clean`. One `owner` interval requires a new owner notice and one `page` interval requires a new page. Represent a single outage requiring escalation as **one** page interval covering the whole incident, including the initial warning period. An owner message and a page can reach different people.
3. Explicitly adjudicate quiet stretches, including expected promotions and missed failures learned from downstream consumers. Every unlabeled tick prevents selection and sets cost to null. An interruption there increments `unlabeled_interruptions`. It cannot score a hit or be counted as an interruption during a verified clean period. At least one clean tick, one owner incident and one page incident are necessary to compare both deadlines. Even a complete ten-tick example supplies little evidence about future performance.
4. Choose cost weights and total budgets for the evaluation horizon before looking at results. The absolute caps scale with the horizon you choose. To test a monthly allowance, score the relevant month and avoid splitting an open episode at its boundaries. Keep candidate order fixed. Validate the chosen thresholds alone on later, independently reviewed data, with the same label definitions and rates of permitted interruptions. If the holdout lacks a required class, report that uncertainty.

## How the score works

- Each candidate varies only the warning and page ages. Urgent reader impact, rejected drafts, missing verification, suppression and resolution use the underlying alert rules. Earlier owner action could have changed a future release in practice. This replay holds the observed release sequence fixed.
- A match needs the requested route within the incident, with the episode also starting within it. A preexisting episode escalating during an unrelated later outage cannot claim a catch. An owner message alone cannot satisfy a page requirement. This deliberately conservative rule can undercount useful warnings that began before the labeled interval. Review those cases with owners.
- Only the first qualifying interruption earns a match per interval. All owner notices and pages count against budgets, including correct ones and repeated notifications after apparent recovery. Resolution messages are reported separately without cost. `clean_owner_notices` counts notices during verified clean periods. `unmatched_pages` counts pages during labeled periods that earned no new match, including stale and repeated escalations.
- Delay is the tick of a match minus the first tick of its incident. `max_delay_ticks` caps the largest individual matched delay. A timeline with no matches reports zero delay. Always interpret it alongside misses. `max_misses` covers both routes together and `max_missed_pages` separately limits missed page incidents.
- For complete labels, total cost is `missed_owner × miss_owner + missed_pages × miss_page + owner_notices × owner_notice + pages × page + delay_ticks × late_tick`. Use integer weights from 1 to 1,000,000,000 in a consistent unit. Only candidates within all budgets can win. Ties prefer fewer missed pages, total misses, pages, owner notices, delayed ticks and finally earlier input order.
- The operation accepts 1–64 candidates, 1–10,000 ticks and up to 100,000 candidate-tick evaluations. [Transport limits](api.md) also apply. Scores are deterministic descriptions of proposed interruptions. Actual delivery, recipient acknowledgement and recovery speed need independent measurement.

[Regression tests](../tests/attention.rs) compare the score counts to actual preview events, exercise stale and repeated escalation, and verify refusals for incomplete coverage and infeasible budgets.

The optional candidate setting `recovery_ticks` delays resolution until enough consecutive healthy closes. It defaults to one. An impact page with a fresh, externally supplied `impact_generation` can count for a new label during an older episode. Matching uses the event tick and route. Identity quality is the producer's responsibility. An ordinary escalation from a prior episode cannot earn this credit. Compare [the original routing schedule](attention-study.md), [recovery tradeoffs](recovery.md) and [external incident identities](impact.md).
