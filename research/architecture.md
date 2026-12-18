# Where to run Sketchy and when to interrupt someone

**Decision.** Start with the Rust library inside the job that already knows when an input is ready. Expose the same analysis to agents over stdio MCP and to trusted local jobs over HTTP. Add a customer-operated worker and a durable incident ledger when multiple jobs must coordinate recovery and notification. Keep database credentials with the customer and leave external notification disabled until an owner has evaluated actual incidents. No frontend is required.

The [retail backtest](retail.md) explains why. The selected rule caught 51 of 97 short, small-cohort conversion errors despite opening zero incidents on the unmodified holdout. A statistically unusual day, a violated contract, and a customer needing an immediate response are three separate observations. A billable amount in the wrong unit can be consequential before any histogram moves. For that case a source-side reconciliation against authoritative currency and pricing data must be able to act independently.

## What runs today

| Surface | Behavior | Boundary |
|---|---|---|
| [Rust library](../src/lib.rs) and [monitor](../src/monitor.rs) | Fixed numeric or categorical histogram, nulls and invalids. `Monitor::new(policy)` then `observe(window)` for one series in tick order. | Caller owns the population, clock, finality, persistence and order. Within-bin changes and relationships between fields can disappear. |
| [SQL](sql.md) | The [planner](../src/sql.rs) generates a statement for one field or combines up to 32 policies for the same relation and tick. `sql_batch` can validate returned counts in policy order against one shared total. Dialects cover PostgreSQL, MySQL, Snowflake, BigQuery and Trino with Iceberg. | A runner must execute the statement under the right identity. Accounting for all **visible** rows cannot certify that a role had access to all expected rows. See the dialect matrix for live versus offline coverage. |
| [Stream CLI](streaming.md) | Combines disjoint partition counts. Each partition closes each tick in order with a verified row count or a missing marker. A [Kafka example](kafka.md) reads a bounded range from a trusted local broker. | Process memory only. Dense logical offsets, eight recent frames per partition for duplicate recognition, 256 partitions and 128 pending ticks per series. Continuous consumption, durable broker positions and restarts belong to the adapter. |
| [MCP and HTTP](api.md) | [Shared typed operations](../src/operations.rs) inspect CSV samples, compare, plan, decode, replay and calibrate. No stored state between calls. | A replay starts fresh. The 2,048-window and 100,000 bin-window limits and [transport limits](../src/server.rs) restrict interactive work. Use library or CLI for long runs. |
| [Calibration](../src/calibration.rs) | Explicit costs for misses, false openings, delay and time active outside incidents. Filters by hard caps before choosing the lowest cost. | Every unlabeled tick is assumed clean. Untyped labels credit coincident openings. Signal-specific labels require a new series opening from that signal. This score alone cannot authorize paging. |

The decision belongs to whoever understands the source publication and failure cost. A database extension per vendor adds separate release paths and cannot see upstream completion by itself. A hosted row collector centralizes scheduling but moves the largest and most sensitive data across a boundary. A library plus customer-local execution fits both the warehouse job and stream processor. It requires a conformance suite and operational ownership at each site. [Uber's D3 engineering account](https://www.uber.com/ca/en/blog/d3-an-automated-system-to-detect-data-drifts/) describes the value and maintenance cost of source-side computation, including reruns and backfills.

## Proposed production extension

Everything below is a design and sizing exercise. These endpoints, tables, delivery guarantees and operations require additional implementation.

### 1. Enroll a series

A reviewed manifest binds an opaque series ID to dataset and field identity, logical type, units, row grain, exclusions, population filter, segment, join semantics, null conventions, UTC origin, cadence, layout and schema version. A change to any of these creates a new series version. Explicitly budget segment cardinality. In the sizing model a second segment doubles series count. A policy version binds thresholds, training history, owner, licensed uses of aggregates, impact conditions, incident grouping and response deadline to that series. A new threshold can reuse compatible profiles for a separate replay. Never splice two layouts into a reference.

Assign tick `t` the half-open interval `[origin + t × cadence, origin + (t + 1) × cadence)`. Restrict the first service to fixed-duration UTC windows. A business-local calendar needs an explicit slot mapping for holidays and daylight-saving transitions. The current modulo calculation would silently shift the comparison by an hour in some markets. [Uber's Chaperone post](https://www.uber.com/gb/en/blog/chaperone-audit-kafka-messages/) reports apparent loss from comparing records clocked at different stages.

### 2. Collect the least necessary evidence

1. A customer-local runner accepts an approved manifest ID and tick. It resolves the read-only role, table, snapshot, statement timeout, maximum bytes or workload budget locally. Regenerate SQL from that manifest. Never hand an agent arbitrary SQL execution or credentials. Fetch a completion manifest from the producing job, including expected partition IDs and totals or an equivalent independently audited receipt.
2. For SQL, inspect the actual plan and pin a consistent source revision for related fields. Abort on source version, access policy or accounting mismatch. For streams, capture producer epoch, physical offset ranges, logical sequences, event-time boundaries, expected rows and finality markers. Keep row-level data inside the processing boundary. Record late and rejected events separately. Repartitioning changes the epoch and requires an explicit handoff.
3. Send only approved aggregates and opaque provenance references to the ledger. Keep category dictionaries local where sensitive, using a shared layout ID and indexed counts. Treat small counts and rare groups as sensitive. Apply tenant-scoped authorization, encryption in transit and at rest, retention limits and audited reads. A redacted view must mark hidden data unavailable. Replacing suppressed counts with zeros would corrupt the distribution.
4. Run the ledger in the same trust domain initially. Separate authenticated producer, analyst, policy approver and delivery roles. An agent can query an explanation or run a counterfactual. It cannot certify coverage, approve a rule, issue a page or change a source. The local HTTP process is unsuitable as a network authorization boundary.

### 3. Persist one versioned history

Proposed internal API shapes follow. Tenant identity is derived from the authenticated principal. Revision IDs and source coordinates travel as strings where JSON number precision could be lost.

```text
PUT /v1/series/{series}/ticks/{tick}/revisions/{revision}
  { predecessor, manifest_id, layout_id, source_epoch, snapshot_ref,
    coverage_ref, observed_rows, bins, nulls, invalid, finalized_at }
  -> { receipt_id, digest, state, current_revision }

GET /v1/series/{series}/decisions?from=...&through=...&generation=...
  -> { through_tick, coverage, decisions, next_cursor }

GET /v1/incidents/{id}
  -> { owner, status, evidence, affected_contracts, coverage, timeline,
       actions, delivery_receipts, corrections, runbook }

POST /v1/incidents/{id}/adjudications
  { request_id, outcome, impact, event_start, event_end, cause_ref, note_ref }
  -> { adjudication_id }
```

| Record | Key within a tenant | Invariant |
|---|---|---|
| Immutable profile | series, tick, revision | A canonical digest covers counts, source identity and coverage evidence. Exact retry returns the receipt. Changed body at the same key conflicts. Revisions require an authorized correction with matching predecessor. |
| Cursor and checkpoint | series, policy version, generation | Store last applied tick, frozen slot counts and training provenance, per-rule streaks and active flags, engine version and checkpoint checksum. For streams include pending bins, logical sequence history and physical positions. |
| Decision | series, policy version, generation, tick | References the selected revision, policy digest and engine build. Preserve earlier generations for audit. |
| Incident | owner, dataset, impact contract, failure family, episode ID | One active episode per grouping key under a uniqueness constraint. Persist all contributing rule and series IDs. |
| Delivery | incident ID, transition sequence, destination | One outbox entry per transition and destination. Store attempt state, expiry and provider receipt. |

For each series take a short [PostgreSQL row lock](https://www.postgresql.org/docs/current/explicit-locking.html#LOCKING-ROWS) on a pre-created cursor. Process the next scheduled tick only. Store the decision, checkpoint changes and a durable incident event in one transaction. Acknowledge source delivery only after its input and required position data are durable. A separate worker serializes incident events on the grouping key, checks event ID and freshness, commits the episode and delivery outbox together, then dispatches after commit. A process crash after send can still duplicate a notification. Require downstream idempotency or reconcile the provider receipt before retrying an ambiguous send. This follows the [transactional outbox guidance](https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html).

Hold future ticks until predecessors arrive or their coverage deadlines expire. An expiry emits an incomplete observation and a feed-level coverage event. A stalled stream partition may require restoring the source sequencer or rebuilding from an agreed checkpoint. Never invent a watermark. A later correction creates a new revision, restores the checkpoint **before** the affected tick and replays through the head in a shadow generation. If a training tick changes, rebuild every dependent slot and subsequent streak. Compare against the prior generation, catch up and atomically swap the active pointer only if the expected head still matches. Reconcile open incidents once. Keep historical notifications in the audit trail and disable historical dispatch. If retention prevents replay, record the gap and retrain under a new generation.

### 4. Decide what deserves attention

| Situation | Evidence and operational response |
|---|---|
| Collecting or late | Show expected and arrived partitions, deadline and last complete tick. Missing or unsupported evidence interrupts the relevant streak and cannot clear an active signal. An independently scheduled watchdog must notice a totally silent feed. |
| Complete and empty | Score volume against a trained reference. Shape and rates with undefined denominators remain unknown. A separate minimum-row contract can operate during training. |
| Training | Pool the first eligible windows per slot, then freeze. Admit a reviewed clean history and pin its provenance. Replay an alternative reference before promoting a changed regime. Keep direct integrity checks enabled throughout. |
| Breach | Show signed change, denominator, affected bin or threshold, slot, support and source revision. A review remains inspectable. An incident rule requires persistence or the configured urgent threshold. |
| Incident | Group related observations under one active episode. Respect the response deadline for urgent cases. Route independent causes or criticality increases separately. Acknowledgment records ownership. It never changes the reference. |
| Recovery | Require all contributing conditions to clear under their approved policy or receive an explicit adjudication. The current detector requires consecutive supported values below 80% of threshold for each active rule. A lone healthy tick can still have `incident=true`. |

Use [Alertmanager's grouping and inhibition model](https://prometheus.io/docs/alerting/latest/alertmanager/) as a precedent. Eighty field changes from the same missing partition should produce one feed incident and attached evidence. A concurrent currency violation with independent proof still deserves its own escalation. A fixed owner quota can hide a harmful second incident. Treat the attention budget as a **release criterion** and a reason to suspend low-priority automation, with an explicit independent path for critical contracts.

Replay a full owner portfolio chronologically, including planned changes, outages and clean history. Score both raw openings and grouped notifications, counting missed incidents, first actionable detection delay, false interruptions per owner-week, stale active time and unsupported time. Measure delivery delay too. A daily check cannot meet a 15-minute response target. The [Google SRE workbook](https://sre.google/workbook/alerting-on-slos/) treats recall and recovery time as first-class considerations alongside precision. Track confirmed harm, benign change and unknown separately. Sample quiet windows and reconcile externally discovered misses. Feedback only on opened incidents biases the exercise. Reject promotion if a critical failure class has insufficient examples, misses exceed its budget, or no candidate meets the workload cap. Keep prospective shadow evaluation separate from the period used to tune.

### 5. Size the first deployment

The following **illustrative inputs** need validation against measured plans, local limits and provider bills. Model one customer with 100 hourly tables, 20 fields each, one segment, 32 bins, 168 seasonal slots and eight training observations per slot. All tables publish simultaneously. Use a 30-day month and a five-minute collection deadline. Scale the number of tables while holding shared capacity constant.

| Quantity | 1× | 10× | 100× |
|---|---:|---:|---:|
| Field windows each hour | 2,000 | 20,000 | 200,000 |
| Field windows per month | 1.44 M | 14.4 M | 144 M |
| Decisions/s required within 300 s | 6.7 | 66.7 | 666.7 |
| One reference payload, MiB | 87 | 872 | 8,716 |
| 90 days of ledger payload, GiB | 12.36 | 123.60 | 1,235.96 |
| Source scans per month, TiB, separate / combined | 140.6 / 70.3 | 1,406 / 703 | 14,063 / 7,031 |
| Best collection time in seconds, separate / combined | 500 / 25 | 5,000 / 250 | 50,000 / 2,500 |

- Each reference uses `series × 168 × (32 + 2) × 8 bytes`, excluding map, rule, layout and live stream overhead. A shape or tail policy also keeps a second valid-value reference, doubling the counter payload for those series. At full coverage, 1,344 hours or 56 days are required for training. That leaves only 34 days after training in a 90-day rolling history. Retain a verified checkpoint and its reference evidence beyond that horizon or accept that old corrections may require rebuilding. [Stream memory](streaming.md) adds a separate per-active-series cost.
- Assume 1 KiB per compact input and 2 KiB per decision plus metadata. Ledger payload equals `hourly series × 2,160 × 3 KiB`. Add indexes, replication, backups, revisions, checkpoint versions and outbox separately after measuring serialized sizes. Avoid rewriting all 168 slots on every tick. Persist immutable reference blocks and small cursor deltas. Partition history by time and isolate tenants with disproportionate backfills.
- Assume a separately projected field reads 0.1 GiB including repeated keys, while the 20-field projection reads 1 GiB per table. Multiply by executions and 720 hours. At a hypothetical internal transfer price of $5/TiB, the 1× scan bill is about $703 versus $352 per month. A $500 scan allowance buys roughly 71 tables separately or 142 combined. This excludes compute, operators and customer support. No profitability estimate is possible without their costs and a selling price. Measure actual partitions, billed bytes, runtime and contention per engine. For [BigQuery](https://docs.cloud.google.com/bigquery/docs/best-practices-costs) cap billed bytes where applicable. A dry run alone is inadequate on row-secured tables.
- The combined plan projects `1 + 20 × (32 + 2) = 681` counts, inside the planner's 1,000-column limit. We assume the SQL fits 512 KiB and the engine accepts it. At 32 bins, 30 fields would already require 1,021 columns. Split the plan under a consistent source revision and recalculate the scan budget. One statement does not guarantee one physical scan.
- Assume 20 permitted concurrent queries and five seconds per query under load for either projection. Time is `ceil(queries / 20) × 5 s`, before queuing, retries or dispatch. Separate field queries already miss the example deadline at 1×. The combined aggregate per table leaves only 50 seconds of slack at 10×. At 100× even combined queries require at least 167 concurrent slots to finish in five minutes. Prefer summaries produced during the source write or stagger publication where deadlines permit. Increasing load on a transactional primary is a poor default.

### 6. Operate without a frontend

**Proposed 03:00 recovery drill.** A permission change leaves a query successful but hides two partitions. The producer manifest and visible total disagree. Record the query ID, role fingerprint, expected versus visible counts, last good tick and failed check. Open one coverage incident and freeze dependent evidence. If both the control and measured data come through the same filtered view the failure can remain invisible. Test this explicitly with a separately authorized upstream count.

Expose an authenticated pause per feed, per delivery route and globally through the existing on-call control system. A collection pause protects the source and preserves coverage reporting. A delivery pause leaves evidence collection and the independent watchdog running. Record actor, reason and expiry. Do not release a backlog of stale notifications on resume. Reconcile current episodes against provider receipts. Roll back by pointing to a previously replayed policy generation, preserving prior decisions. If the control store is unavailable, stop automated delivery and trigger the external watchdog from missed heartbeats.

Before rollout, test process death at each commit boundary, out-of-order corrections, stale leases, a lost provider response, partition stalls, source-side cost exhaustion and a failed restore. Track publication-to-decision latency, overdue ticks, rejects by cause, replay lag, query bytes and duration, open incidents by owner, oldest undelivered transition and unmatched receipts. Use opaque IDs and keep raw values out of logs. Require a recovery drill using only documented tools and existing on-call access before enabling any route.

External references checked December 17, 2026. Measurements of detector behavior are in the linked experiments. All service sizing, role boundaries and release criteria above are proposed design choices.
