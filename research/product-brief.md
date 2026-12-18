# Sketchy · A release check for data

**Who should try it first?** An analytics engineer who owns an orders export and has to explain why yesterday's file is still visible or why the prices in today's file are wrong. They have a private draft, a publisher they control and an independent record of what customers were charged.

## The moment to sell

A dbt build succeeded. The test log is green. Two prices were swapped before the table was sealed. Every bucket, total and percentile still looks right. **Should the new table become visible?**

Sketchy checks the private table against the payment record. The answer is **reject**. The two mistakes cancel in the total but differ by 200 cents in absolute terms. Keep yesterday's release visible. Give the owner the draft identity and the two mismatches in aggregate. A still-open control ledger would have produced a **hold** while the upstream job caught up. A **pass** makes the exact release eligible for a guarded commit.

Try it with `target/release/sketchy demo`. The [full rehearsal](../integrations/pilot/README.md) runs six real dbt builds on disposable PostgreSQL. Five attempts leave the consumer on the previous version. The corrected release advances it once.

## Where it fits

| Entry point | What to ship | Why this sequence |
|---|---|---|
| [dbt Core job](dbt-path.md) | Start here. Run one Rust step after a private build. Require specific tests and check what ran. | Easy to try alongside a team's existing workflow. The build needs isolation or users may already have seen the data. |
| [PostgreSQL](postgres-path.md) | Start here for execution. A read-only collector checks the actual table. A separate SQL guard demonstrates conditional publication. | Verifies the handoff without installing server code. The current guard is a reference for small orders batches. |
| [Snowflake](snowflake-path.md) | Trial next with a read-only query and aggregate result. | Measure local compute cost, privileges and the customer's publication path before committing to a Native App. Only offline validation so far. |
| [MCP and local HTTP](api.md) | Use the same engine for investigation and policy replay. Optionally expose one read-only journal. | An agent can explain what changed and why an owner was contacted. Keep database credentials, publication and delivery with the job. |

The first offer is a **shadow pilot** for one feed. A dbt package could later automate handoff and a PostgreSQL extension could reduce collection cost if a measured bottleneck warrants it. A team already running a good SQL join may need neither. In our [six-case comparison](positioning.md), explicit SQL plus build checks made the same release decisions. The reason to adopt Sketchy would be lower effort managing evidence, stale approvals, failed attempts and interruptions across jobs. That remains a hypothesis.

## What warrants attention?

| Situation | Release action | Proposed human response |
|---|---|---|
| Authorized discount, matching amounts, unusual histogram | Pass if only an advisory rule fires | Leave a review note |
| Ledger is still catching up | Hold | Stay quiet until the warning age |
| Wrong prices with a closed, matching control | Reject | One owner notice if still broken at the scheduled check |
| Approved draft was never committed | Keep the last verified version | Escalate when the reader deadline arrives |
| Reader impact independently confirmed | Check the visible revision | Page immediately. A separate confirmed incident can escalate again |
| A new audited release is visible and health checks are clear | Record the verified head | Resolve the open incident |

The [journal](journal.md) records proposed messages. This build has no delivery integration. A watchdog must report missing scheduled closes. Deadlines and policies are illustrative. Replaying a history of outages, authorized promotions and quiet periods lets the owner set a budget for delay, missed harm and unnecessary interruptions. [Read how false recovery can erase pages](attention-study.md) and [why incident identity matters](impact.md).

## What the tests support

See [the two timed trials](qualification.md) for the complete path from an observed release to a proposed interruption.

- **A delay and a defect need different responses.** The [four-hour synthetic run](qualification.md) held 140 drafts and rejected 80. On its deliberately failure-heavy schedule the journal proposed 20 pages, suppressed 480 retries and refused all 40 conflicting deliveries.
- **A pass can be revoked before publication.** Of 110 passing audits in the [90-minute trial](qualification.md#observed-commits-and-alerts), the publisher applied 90 and correctly refused 20 whose approvals had been revoked. MCP and HTTP both agreed with the recorded history.
- **Correctness depends on evidence.** On public retail transactions with introduced faults, an original-price ledger found every affected 100× conversion day. With the same error on both sides, 44 of 97 bad days passed. Every shared price swap passed. [Retail replay](retail-pilot.md).
- **Count the cost at the source.** The grouped PostgreSQL collector reduced 32 historical queries to one in the 16-window test. The paired median fell from 1,429 ms to 838 ms. With the new diagnostics, two readers reached 2.21 audits per second in controlled bursts on two CPUs. Four readers provided little gain. [Paired comparison](paired.md) · [Concurrency](concurrency.md).
- **Keep the first pilot bounded.** The audited projection is a key, an integer value and a tick. Drafts are capped at 100,000 rows because the digest materializes the ordered values inside PostgreSQL. Large warehouses need partition isolation, immutable manifests and their own measurements. [Operating agreement](pilot-design.md).

## What would change the recommendation?

Run a blind comparison over an owner's past releases and new shadow closes. Include known problems, unlabeled quiet days sampled for review, planned changes and at least one deliberately unreliable control. Compare against the team's current SQL and orchestration. Track bad releases missed, good releases delayed, stale-reader minutes, time to explain a failure, compute cost, and proposed pages that the owner would actually act on. Only consider enforcing checks with a trusted independent source and an owner-approved rollback path. If the existing job is as reliable and cheaper to operate, keep it.
