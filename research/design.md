# Sketchy design brief

December 17, 2026 · [Product brief](product-brief.md) · [Research log](README.md) · [Run the tool](../README.md)

## What the job does

Imagine releasing today's orders and payments. The job writes private versions. Sketchy reads **measurements about those versions** and returns one decision for the release. A publisher can proceed on a pass, wait on a hold or stop on a reject. A real publisher still has to verify the decision is fresh and commit atomically.

A histogram can tell the owner that more people bought expensive items. It cannot tell whether discounts ended or someone converted dollars to cents twice. Independent checks give the owner a way to express what must always be true. In the [example release](../examples/wap/release.json), the two tables each pass, yet three payments have no order. That is enough to reject the release.

An audit decision and an alert are different outputs. In the [alert preview](alerts.md) a late draft gets time to finish, a broken join gets one owner message and a missed publication deadline escalates once. The job keeps serving the last known good version in the meantime. A passing draft alone cannot resolve a page. The preview requires evidence that readers have recovered. All messaging is simulated.

## How much detail does it keep?

The source counts values in agreed ranges, plus missing and invalid values. A 32-bin summary takes 272 bytes of counters, whether the window contains ten thousand or a million rows. To compare prices, Rust computes the fraction below each boundary on each side, then finds the largest difference. It compares comparable times in the cycle, such as the same hour of the week when the policy is hourly with 168 slots. It can report a distribution change without assuming any particular bell curve.

![A histogram split at $4.50 reveals a seven-point change](../assets/refinement.svg)

The [resolution check](resolution.md) also bounds how much movement could be hidden. It reports `unresolved` when the ranges cannot answer the chosen question. It points to the most ambiguous interval. A runner with access to both snapshots can add a boundary and recount them. The tool checks that the new counts reproduce the original ones. This is a limit on the detail lost to aggregation. It cannot estimate the probability of business harm.

At one million rows and 32 bins, [PostgreSQL](scan.md) took a median 272 ms to compute one profile on a warm local table. [Rust](scale.md) took about 0.61 microseconds to compare two in-memory profiles. These measurements come from separate benchmarks. The release budget also has to cover source reads, validations across tables, retries and publication. Restrict reads to affected partitions, reuse compatible profiles and cap the number of groups.

## Decision

Make the audit of a private data release the primary workflow. Ship one Rust library and binary that owners can run in their existing data jobs, with the same structured operations available to MCP clients and local HTTP callers. Use the database, lake catalog or stream processor to isolate and publish data. A trustworthy audit tells an owner what changed, what is known to be wrong, what is still unknown, and precisely which proposed revision it examined.

**The most valuable test was a price swap.** The [PostgreSQL integration](publication.md) placed two prices on the wrong items. Every price histogram and quantile stayed the same. The candidate failed only because the source ledger disagreed. Checking more univariate statistics cannot solve this class of problem. Start each monitor with a specific failure and its observable consequence. Use the aggregate checks to find unexpected problems and narrow the investigation.

Confidence is high in the separation of measurement, audit and publication. Confidence in a transferable alert threshold is low. No owner-labeled production incidents were available. Use the Rust release gate first in shadow mode on existing jobs. Keep automatic paging off. Measure decisions blocked or delayed as carefully as missed incidents.

## The problem

A table can change because customers, schedules, instrumentation or business rules changed. A failure can also preserve every column's distribution. A useful tool needs a known population, a reference it can defend, evidence tied to business impact and a way to hold an untrusted release **without creating a stream of unnecessary interruptions**. The same question should have the same answer whether it is asked on a warehouse partition, a branch or a finite stream cut.

The original [Python demo](legacy.md) flagged 898 of 898 retained rows. Comparing raw classifier scores to zero bypassed the learned cutoff. A separate intersection filter removed 73 rows in 19 new countries. This alone changed the volume verdict. The inputs span one morning versus 271 observed dates. The Rust comparison preserves both populations and reports a 19.06 percentage-point drop in lines priced below £5. The [group decomposition](mix.md) attributes 18.59 points of that drop to movement within the UK group. A country mix change alone is insufficient. Different sampling inside the UK remains a plausible explanation.

## What informed the choice

| Evidence | Takeaway for this design |
|---|---|
| [Uber D3](https://www.uber.com/ci/en/blog/d3-an-automated-system-to-detect-data-drifts/) and [Uber DQM](https://www.uber.com/gb/en/blog/monitoring-data-quality-at-scale/) | Compute metrics close to data, retain history for recomputation, and distinguish dataset-level action from per-column investigation. Keep baseline membership explicit when choosing more conservative alarm limits. |
| [LinkedIn ThirdEye](https://www.linkedin.com/blog/engineering/analytics/smart-alerts-in-thirdeye-linkedins-real-time-monitoring-platfor) | Limit the dimensions eligible to interrupt someone. The dimensions that explain a change can be much broader. Measure both absolute effect and affected exposure. |
| [Auto-Validate by History](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/06/Auto-Validate-by-History.pdf) | Select constraints against a budget and inject a range of realistic failures when labels are scarce. Constructed positives do not determine production precision. |
| [Google's SRE Workbook](https://sre.google/workbook/alerting-on-slos/) | Compare time to detect, time to recover, precision and recall. Model the cost of leaving incidents active and interrupting an owner repeatedly. |
| [Cloudflare's lost-log incident](https://blog.cloudflare.com/cloudflare-incident-on-november-14-2024-resulting-in-lost-logs/) | Missing observations are a failure mode themselves. Use independent source coverage, delivery receipts and deadlines. A monitor cannot count events that never reach it. |
| [Practitioner WAP articles](wap.md) | Stage once, audit the exact output, promote under a freshness check and treat related tables as one release when readers need a consistent join. |

The [landscape analysis](landscape.md) evaluates Monte Carlo, Elementary, Scouter, Evidently and TensorFlow Data Validation. Each covers useful parts of this workflow. The idea to test is whether a small portable tool that can replay proposed owner decisions and validate entire releases is easier to embed than assembling several products. There is no head-to-head production evidence that Sketchy outperforms them.

## Decision space

| Option | Strength | Cost and assumption |
|---|---|---|
| dbt checks or orchestrator plugin only | Uses existing lineage, permissions and scheduling | Assumes that system owns every publish, including Kafka-derived data. |
| Extension or UDF per backend | Pushes computation into the engine | Needs installation rights and several compatible implementations. A source alone may not know whether the producer is finished. |
| Hosted service with a new ingestion layer | One scheduling, storage and alerting plane | Adds credentials, retention and availability obligations before the detection policy has proved valuable. |
| **Rust library and local MCP/API with source-side plans** | One comparator and policy engine. Reuses existing publish coordination. Supports offline replay. | Each producer owns its finality proof. There is no central notification state, and the local HTTP service trusts the host. |

Use a plugin to deliver approved inputs and consume decisions when convenient. Defer a hosted coordinator until multiple jobs need one durable history, idempotent publication ledger or shared owner budget. The [architecture and scale model](architecture.md) describes those extensions, failure boundaries and the 10× and 100× cases.

## How decisions work

1. Define the row unit, source revision, stable field dictionary, cohort, calendar, units and outcome. Use a new series version when the population changes. Reconcile missing feeds, nulls, parse errors and duplicates independently. An empty completed window differs from a failed query.
2. Push down count expressions through [SQL](sql.md), or build disjoint [stream summaries](streaming.md). Keep stable bins including both tails. For a small sample, `describe` suggests a layout. Use integer minor units for exact price reconciliation. Avoid sending raw customer data to an MCP transcript.
3. Compare observations against frozen seasonal profiles. The [policy contract](prototype.md) defines reference training, valid-value support, evidence units, directional rules and hysteresis. [Statistical notes](statistics.md) show why sparse categorical distances can be large under no shift. There is no generic independence or false-discovery claim.
4. Diagnose composition, dependence and time. [Mix](mix.md) separates movement inside matched groups from changes in share. [Joint](joint.md) tests whether marginal shifts can account for the cross-tab change under a common-association model. [Gradual](gradual.md) accumulates small directional residuals with a finite horizon. Missing evidence and sparse groups stay visible. None of these diagnostics alone dispatches a page or blocks a release.
5. Run [audit](wap.md) on the proposed revision. A count or business contract breach rejects it. Missing evidence or a configured risk can hold it. An allowed review can accompany a pass. Require an independently trusted manifest and checks for relationships across outputs. A trusted publisher must enforce exact version, generation, policy and approval state in the same visibility change.
6. For ongoing monitoring, apply persistence to the same failure signal, with an explicit urgent override. Surface later changes inside an open incident. Replay the entire policy including recovery on adjudicated histories. Count an early, late or duplicate interruption even if a different fault occurs nearby. The shipped scorer measures fresh series openings. Production grouping by owner and outage requires an independent replay of the delivery policy.

## Evidence that changed the recommendation

- [Retail replay](retail.md) selected a low-frequency extreme-price rule. It caught all 111 tested one-day cases affecting the larger cohort, yet missed 46 of 97 in the smaller cohort. The exposures overlap. These are controlled interventions, not observed business incidents.
- [Product-level normalization](product.md) initially caught 80 of those 97 cases. The [earlier-year replication](replication.md) tied the simpler rule at 49/87 and added seven background openings. Avoid an automatic product-price rule without owner-specific validation.
- [Held-out synthetic stress](stress.md) found no eligible policy among 27 candidates under illustrative limits of one false opening and one miss per month averaged over calibration months. In one scenario adding an urgent override reduced misses from 152 to 97 of 256, while false openings went from 124 to 123. Treat both costs explicitly.
- [Iceberg publication](wap-iceberg.md) reproduced a branch-name race. A stale audit looked at a total of 12 and the visible data totaled 8,012. A separate guarded REST update with rotating generation tags rejected stale state after rollback. [Database tests](wap-databases.md) also checked two competing publishers. [Snowflake and BigQuery publication](wap-warehouses.md) still require live verification.
- [Late deliveries](delays.md) distorted the apparent mix in 323 five-second windows when the collector allowed no grace. Eight seconds of grace reduced this to three but left eight of 40 incidents without two consecutive complete readings. Incomplete evidence and time since the last verified release need separate monitoring.

## What breaks and what to do

| Assumption | Counterexample | Smallest useful response | Remaining risk |
|---|---|---|---|
| Complete-looking data is complete | Collector and reference share the same filtered permissions | Attach an independent manifest. Reject inconsistent counts and hold absent verification. | A common upstream error can fool both. |
| More sensitive thresholds always find more incidents | A long active incident obscures new failures | Measure stale active time and per-signal escalations. Score fresh openings conservatively. | Grouping can hide a second failure. |
| A delayed confirmation is affordable | A one-window unit error has already reached consumers | Use pre-publication reconciliation and first-breach holds on high-cost contracts. | Holds themselves can break a freshness promise. |
| Every historical alarm is labeled | Prior alerts determined which cases were investigated | Review sampled quiet periods. Include external incidents, expected changes and paired synthetic controls. | Production precision remains unidentified until adjudicated. |
| A matching digest authorizes a publish | A client supplies invented passing checks | Verify a trusted job identity and source manifest, independently enforced contract and current approval under the publisher lock. | Authentication, expiry and revocation are integration work. |

At 03:00, a stale consumer after a failed gate is an incident candidate even with perfect source histograms. Check last good release, affected deadline, failed check, collector role, input manifest, candidate and visible revisions. Pause only the affected route. Preserve the prior good version, investigate the held draft and issue a new generation on rollback. Never replay old pages after recovery. The [review](review.md) covers reproductions and fix estimates. The [architecture guide](architecture.md) distinguishes the current binary from proposed operations.

## Rollout decision

Pilot one consequential dataset with an owner, an independent ledger and a measurable publication deadline. Begin by recording what would have passed, been held, or been rejected. Review false holds, harmful passes, unscored windows, time stale, undetected incidents found elsewhere, and distinct interruptions. Agree on tolerable costs before unblinding a later evaluation period. Enable blocking only for contracts with defensible provenance and measured operational value. Require a tested rollback and an exercised publication guard. Defer automatic paging until the owner can distinguish a broken draft from a customer-facing incident.

The project-scoped decision search returned no relevant earlier decision. The original GitHub branches, four supplied articles and linked experiments are the working precedents. Source links and reproducibility instructions are adjacent to each claim or in its linked report.

## Follow-up on attention costs

In the [four-hour Rust test](timing.md) a rule that opened immediately on a two-point rise in missing values detected 119 of 120 injected incidents and opened 127 extra incidents. Requiring two consecutive breaches left one false opening and missed 40 incidents. A very quiet policy can be costly. Use these examples to decide what to measure on the real job. The error rates depend on the generator and the rate of actual incidents.

The [urgent-rule study](hybrid.md) tested 16 additional seeds. A six-point urgent trigger reduced misses from 644 to 170 in 1,920 incidents but still missed every weak one-tick failure. Inverting the relative severity of harmless and harmful shifts led to 1,218 false openings. Treat severity as a hypothesis about harm that needs local testing.

In a separate [publication study](holds.md), a statistical shape hold blocked 498 legitimate discounts while passing 300 of 500 injected faults. Independent reconciliation guarded against price swaps, but its result depended on the ledger's own correctness. A targeted tail rule added value in the promotion scenario and imposed large delays under a different mix of valid business changes. Track harmful publications, time stale, interruptions, and quiet failures as separate outcomes.
