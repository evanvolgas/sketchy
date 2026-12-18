# Sketchy research log

[Start with the design](design.md) · [When would I get a page?](alerts.md) · [What does it cost?](scale.md) · [Use the API](api.md) · [Inspect a WAP request](../examples/wap/audit.json) · [Review the weaknesses](review.md)

See the [product brief](product-brief.md), [release trial](qualification.md), [public retail failure tests](retail-pilot.md), [throughput](concurrency.md) and [alert tradeoffs](impact.md) for the follow-up. This log covers the original four-hour study. See the [second product block](product-log.md) for the dbt release workflow, PostgreSQL guard, Snowflake bridge and durable journal.

The workspace is shared. Agents wrote their source, tests and reports here. All 25 research and integration assignments finished in parallel waves of up to three. Two separate four-hour experiments used the local machine during the original study. The [follow-up qualification](qualification.md) added another four-hour experiment and a 90-minute publication trial. All times on this page are UTC on December 17, 2026.

| Parallel wave | Agent assignments | Evidence |
|---|---|---|
| Prior work | archaeology, statistics, landscape | [Original Python replay](legacy.md), [statistical choices](statistics.md), [five alternative systems](landscape.md) |
| Integrations | sql, streaming, mcp | [Five SQL dialects](sql.md), [stream completeness](streaming.md), [MCP and HTTP](api.md) |
| Experiments | retail, bench | [UCI invoice replay](retail.md), [simulation and held-out seeds](stress.md) |
| Service design | architecture, kafka | [Execution model](architecture.md), [Kafka broker test](kafka.md) |
| Review | review, audit | [Adversarial findings](review.md), independent reproduction of the retail, product and synthetic counts |
| Diagnosis | mixture, relationships, gradual | [Composition vs group rates](mix.md), [cross-field changes](joint.md), [small sustained drift](gradual.md) |
| Write, audit, publish | wap_databases, wap_iceberg, wap_warehouses | [PostgreSQL and MySQL](wap-databases.md), [Iceberg](wap-iceberg.md), [Snowflake, BigQuery and Kafka](wap-warehouses.md) |
| Publication review | wap_review | [Regression tests](../tests/wap.rs) for stale identity, invalid approvals and contradictory inputs |
| Publication integration | wap_e2e | [PostgreSQL release decision and commit](publication.md) |
| Attention and missed failures | hybrid, holds | [Urgent signals](hybrid.md), [blocked and missed releases](holds.md) |
| Scale and approximation | scale, resolution, scan | [Library benchmark](scale.md), [hidden movement](resolution.md), [PostgreSQL performance](scan.md) |

The lead agent built and integrated the detector, calibration, operations, WAP engine, product follow-up, timing experiments, logo, two-pass refinement, PostgreSQL optimization and alert preview. See [product context](product.md) and the [earlier-year protocol](replication.md).

## Timed research

- 15:07 — Started with the original GitHub repository at 7a297f6.
- 15:08:59 — Began 2,880 five-second windows comparing delayed event handling strategies. The independent source simulator writes aggregate counts to `.local/live/windows.csv` and progress to `.local/live.log`. [Rust analysis](../examples/delays.rs).
- 15:13:58 — Began 14,400 one-second windows through the [Rust stream aggregator and monitor](../examples/soak.rs). Twelve policies are evaluated per hour. Hourly progress goes to `.local/soak.log`.
- 15:39 — First 360 five-second windows had closed. Both experiments were active. No external data services or paging targets are used.
- 15:40 — Fixed the [replication criteria](replication.md) and retrieved the unused 2009–10 sheet of UCI Online Retail II.
- 16:14 — First Rust hour completed with 3,034 retries and 47 incomplete windows. The earlier-year comparison did not confirm an improvement from product history.
- 16:15 — Started an additional integration agent, `wap_e2e`, to connect the Rust decision to a disposable PostgreSQL publisher.
- 16:17 — The 20th agent completed the [PostgreSQL integration test](publication.md). Two wrong prices left every histogram count unchanged. Source reconciliation held back the bad version.
- 16:54 — No active agent assignments. The delay lab closed 1,260 windows. In hour one of the Rust run a 0.02 threshold produced 31 false openings and no misses. At the same threshold two-window persistence produced zero false openings and ten misses.
- 16:55 — Two follow-ups began. The `hybrid` agent is testing preselected urgent overrides on the stream generator. The `holds` agent is measuring held-up benign releases versus unsafe passes through the actual WAP gate.
- 16:58 — Both follow-ups completed. [Urgent versus persistent rules](hybrid.md) and [the cost of WAP delays](holds.md) bring the total to 22 finished subagents. Remaining jobs are the ongoing timed experiments.
- 17:14 — After two Rust hours, the 2-point rule with one observation had 60/60 matches and 66 false openings. With two observations it had 40/60 and zero false openings. The other lab passed 1,440 closed windows.
- 18:14 — Three hours of the Rust lab completed. The delay lab passed 2,160 windows. Formatting, Clippy with warnings denied, release build, 70 ordinary tests and four separately enabled live integration tests passed.
- 19:05 — Three assignments began to measure profile cost, approximation and the cost of SQL execution. Their feedback led to a resolution check and an optimized PostgreSQL plan.
- 19:09 — All 25 agent assignments finished. The [delay experiment](delays.md) completed all 2,880 windows. Waiting 20 seconds for late data confirmed all 40 synthetic incidents, with 42 windows still incomplete. The local release exposes 16 MCP/API operations including [alert previews](alerts.md).
- 19:14 — The [four-hour Rust test](timing.md) completed 14,400 windows. All 48 scores matched the replay on shared fields. Final checks passed for formatting, release build, Clippy, 79 default tests and five separately enabled container tests. Local HTTP and CLI results also agreed on the pass, reject, alert preview and two-stage resolution examples.
