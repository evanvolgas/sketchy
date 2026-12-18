# Where PostgreSQL fits in Sketchy

**Position Sketchy as a release check for data jobs.** A team can ask “Can we replace today's orders, and who needs to hear about it?” The buyer to test is the data platform lead responsible for release failures. The first user is an analytics engineer who can already build a private table and control the final handoff. Those are customer hypotheses. We have technical results and no evidence yet of buyer demand or willingness to pay.

The easiest first trial is a customer-run Rust process between a staged build and the existing publishing step. Use PostgreSQL as the first tested database and dbt as a source of execution evidence. Keep an optional SQL guard for teams that want PostgreSQL itself to refuse stale approvals. A database extension can be added later if enough customers can install it and an aggregate benchmark justifies that work.

## What a team would try

Start with one scheduled partition of orders, one trusted ledger and a consumer such as a daily revenue export. Agree on the latest useful publication time and the owner of a correction. Each build goes into a private, versioned location.

1. The job runs its existing checks and captures the expected models, tests and source revision. With dbt, [build](https://docs.getdbt.com/reference/commands/build) produces test results, but [the run results artifact](https://docs.getdbt.com/reference/artifacts/run-results-json) lists only executed nodes. Detect omitted checks by comparing the invocation with a separately approved list.
2. A read-only collector profiles that exact candidate and a trusted reference. It checks order IDs and prices against the independent source. The Rust gate returns measured evidence, missing checks and a decision for that specific version. In shadow mode store it without changing what the existing publisher does.
3. After verification, a publisher can require a fresh pass at the point where readers gain access. Keep the previous revision on hold or reject. Under [Write, Audit, Publish](https://www.getdbt.com/blog/testing-is-not-enough-transforming-data-quality-with-write-audit-publish), validate the materialized output once and promote those bytes. Rebuilding after testing requires a new audit.
4. Send a person one actionable explanation, such as “Two prices disagree with the ledger. Yesterday's release is still visible. The export is due in 35 minutes.” Keep routine changes in the receipt. The [routing preview](alerts.md) simulates owner, page and recovery actions. Delivery and receipt persistence need a trusted coordinator.

The first successful demo should show a wrong batch that **looks statistically normal**, a benign change the owner should allow, and a stale approval that fails at publication. That tests what the product contributes beyond a chart or a table diff.

## Distribution options

| Entry point | Installation burden | What it controls | Evidence that would change the choice |
|---|---|---|---|
| Rust command in the existing job | Ship a binary, configure a source role and supply trusted inputs. No extension installation for ordinary profile queries. | Cross-system evidence, dry runs and a gate exit code. The caller still controls publication. | If teams cannot deploy a process near their data, test a warehouse-local package. |
| dbt integration | Require private targets, artifact access, a defined expected selection and a final publication step. | Models, graph context, tests and familiar CI output. A passed test cannot guarantee the same relation is still staged. | If most users only need established dbt assertions, leave those there. Verify demand for cross-job releases and lower review burden. |
| Optional SQL-only PostgreSQL guard | DBA provisions a trusted schema and roles, a stable reader view, sealed revisions and an approval authority. | Conditional publication and an idempotent record under one head lock. No native code in the backend. | Prefer an existing publisher where it already enforces equivalent conditions. |
| Native PostgreSQL aggregate | Build, install and maintain compatible server packages. Requires a supported extension deployment path. | Potentially efficient per-group collection and SQL ergonomics. It still needs source closure, a trusted policy and a publication decision. | Reconsider if source CPU or scanning dominates a real workload after SQL optimization and the operator accepts server-side code. |

PostgreSQL [requires extension files on the server](https://www.postgresql.org/docs/17/sql-createextension.html) before a database can load them. Privilege to load a trusted extension does not supply those files. [RDS documents supported and allowed extensions](https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/PostgreSQL.Concepts.General.FeatureSupport.Extensions.html). [Cloud SQL disallows custom extensions](https://docs.cloud.google.com/sql/docs/postgres/extensions#request_support_for_a_new_extension). For self-managed fleets, [pgrx](https://github.com/pgcentralfoundation/pgrx) supports Rust packaging and major-version testing. A useful prototype would return bounded integer counters with an explicit layout ID and a [partial aggregate combine function](https://www.postgresql.org/docs/17/xaggr.html). Benchmark it against the current [grouped SQL](scan.md) at equal correctness, parallelism and data visibility. The 32-bin query took 272 ms on one warm million-row local table. It offers a concrete baseline under those conditions.

## What is already available elsewhere

- [Elementary's dbt project](https://github.com/elementary-data/dbt-data-reliability/blob/master/macros/edr/tests/test_table_anomalies.sql) already implements table anomaly testing with configurable seasonality. Generic drift detection is a weak reason to switch.
- [Datafold describes dbt CI integration and impact reports](https://www.datafold.com/blog/datafold-dbt-ship-better-data/). A customer mostly interested in seeing what a change affects has an existing option.
- [SQLMesh has blocking audits](https://sqlmesh.readthedocs.io/en/stable/concepts/audits/). Its documentation distinguishes pre-promotion isolation during a plan from a run that may already have changed production data. Ask which operation actually controls visibility in the customer's stack.

The hypothesis worth testing is that teams with several producers want one portable release receipt, a replay of how often it would have interrupted someone and an enforceable handoff. A team already getting this behavior from a model framework and a few SQL tests may gain little from a separate product. No comparative accuracy study was run.

## A working guard without an extension

The [optional integration](../integrations/postgres/README.md) uses ordinary tables, views and PostgreSQL functions. Its [full pilot](../integrations/postgres/pilot.sh) uses a read-only PostgreSQL login for the [Rust collector](../src/pg.rs) and separate roles to record the result and publish. The [protocol test](../integrations/postgres/check.sh) separately exercises the real Rust gate, retries and conflicting decisions. [The SQL](../integrations/postgres/guard.sql) separates writers, observers, auditors, publishers, readers and policy authorities. Readers see only a stable view. [A locking read](https://www.postgresql.org/docs/17/transaction-iso.html) serializes changes to one dataset and scope. An attempt begins before collection, superseding the prior approval as soon as the reservation commits. A new policy generation invalidates previous approvals even when the policy hash is restored.

The following probes passed on December 17, 2026 using disposable PostgreSQL 17.12 instances with 1,000 synthetic orders. See [the four job results](../integrations/postgres/observed.jsonl).

| Probe | Observed result |
|---|---|
| Two orders exchange prices | Both candidate histograms are identical. Two ledger mismatches reject the swapped batch. |
| Omit the reconciliation result | The gate holds. The reader stays on generation 8. |
| Ask the collector to profile the good view while naming the bad revision | The collector passes the good data. The guard detects a digest mismatch and keeps the old revision. A correctly routed audit then permits publication. |
| Attempt to reuse a sealed name | Same tick and exact sealed representation return the same digest. Different data or tick fails. |
| Reserve a second attempt while the first pass exists | The original pass cannot publish, even before the second verdict arrives. |
| Alter candidate hash, policy hash, expected count, base generation or tick | Each mismatched receipt fails to authorize publication. |
| Revoke an approval, submit contradictory verdicts or restore a previous policy | The older attempt cannot publish. |
| Wait past the expiry in an open transaction | The guard checks current wall time and refuses the release. |
| Roll back an applied call | The old reader version and zero publication records remain. |
| Two clients publish the same approved revision | One applies, the other acknowledges historical success. Exactly one record and one generation increment persist. |

The reference controls the visibility of **one small batch in one trusted database**. Multiple outputs require a shared commit identity. The demo uses inline JSONB so the whole candidate is immutable to application roles. A production collector should pin a durable manifest and authoritative check definitions. The Rust decision hash alone does not authenticate the caller. A trusted auditor must bind the correct evidence to a new attempt. The guard checks expiry when making the locked decision. A caller can delay commit, so production jobs need a deadline margin and short transactions. See the [limitations](../integrations/postgres/README.md#boundaries).

## Why source access still matters

In the [coverage probe](../integrations/postgres/coverage.sql), a role with a row policy saw 500 orders out of 1,000. Setting [row_security off](https://www.postgresql.org/docs/17/ddl-rowsecurity.html) made a direct query and a security-invoker view fail when filtering would apply. An explicitly filtered ordinary view still returned 500 rows successfully. [View permissions](https://www.postgresql.org/docs/17/sql-createview.html) and view definitions matter. Keep an independent count and a trusted source manifest even when every SQL query succeeds.

For a full-population collector, use [read-only Repeatable Read](https://www.postgresql.org/docs/17/sql-set-transaction.html), schema-qualified approved relations, an expected role and [bounded statement, lock and idle transaction times](https://www.postgresql.org/docs/17/runtime-config-client.html). Use the same snapshot for comparable inputs whenever possible. For an intentionally tenant-filtered source, define the exact scope independently and test it with that tenant's approved reference. An empty result, an incomplete result and an access failure need distinct outcomes.

## How to decide whether the pilot earns its place

Before turning on blocking, run the customer's current checks and Sketchy on the same scheduled releases. Include backfills, late inputs, genuine promotions and corrections. Ask the owner to label a sample of quiet releases as well as flagged ones. Keep injected incidents and adjudicated production defects in separate scorecards. Freeze criteria before using a later evaluation period.

| Pilot question | Evidence to keep |
|---|---|
| Did it catch something consequential? | Harmful passes and additional harmful releases caught before visibility, by failure family, plus the number of cases without labels. |
| Did it consume attention? | Distinct proposed interruptions per owner-week, extra opens per incident, investigation minutes and healthy releases blocked per 100 confirmed healthy releases. |
| Did it preserve service? | Minutes beyond the consumer deadline, time to publish a correction, source-side p95 audit latency, reads, lock waits and affected queries. |
| Is it adoptable? | Engineer time to first trusted receipt, privileges requested, number of manual release steps, failed recoveries and unowned decisions. |

Agree on limits with the owner. Rehearse missing-test, expired-approval, rollback and stale-source cases. Introduce enforcement first on independently verified contracts whose errors and delay fit those limits. Keep new statistical signals in review while measuring their effect. If labels or coverage are missing, leave the pilot in shadow mode. An absence of observed failures is weak evidence for the safety of a rare event.
