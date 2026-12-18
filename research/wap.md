# The audit boundary in Write, Audit, Publish

A candidate can be wrong in two different ways. It can violate a contract, such as charging in cents where the ledger expects dollars. Or it can look unlike recent data for a legitimate reason, such as a new market. **Use hard checks for the first, contextual evidence for the second, and a separate policy for interrupting people.** An audit failure can safely block a draft without implying that someone needs to be woken up.

## What the four articles change

| Source | Design implication for Sketchy |
|---|---|
| [dbt Labs on SDF builds](https://www.getdbt.com/blog/testing-is-not-enough-transforming-data-quality-with-write-audit-publish) | Build the draft once. Audit the materialized result and publish those same bytes or that snapshot. A second transformation could produce different data. The article describes an SDF preview. It does not establish a universal dbt publication API. |
| [Dagster on pipeline orchestration](https://dagster.io/blog/python-write-audit-publish) | Give writing, auditing and publication separate dependencies. Make publish downstream of a passing audit. If a cleanup step filters failed rows, that creates a new candidate. Reconcile lost rows and audit again. |
| [Bauplan on Git for data](https://bauplan.com/post/write-audit-publish-ship-data-safely-move-faster) ([alternate host](https://bauplanlabs.com/post/write-audit-publish-ship-data-safely-move-faster)) | A sale can span orders, line items and payments. Audit the whole release and its relationships. An atomic catalog switch is a property of the storage and reader protocol. Sketchy can require one release decision across outputs. |
| [lakeFS on controlled publication](https://lakefs.io/blog/data-engineering-patterns-write-audit-publish/) | Keep consumers on the last accepted revision while a new one is evaluated. Track how old that accepted revision is. Repeated holds can become a freshness incident, even while readers get valid data. |

The examples below implement an orchestration boundary in Rust. They require no browser or managed service. They do not install dbt, Dagster, Bauplan or lakeFS integrations. All sources were accessed December 17, 2026.

## Try a release

Build once with `cargo build --release --locked`. The [single-scope fixture](../examples/wap/audit.json) describes a staged replacement of 1,000 order lines. A promotion could change the share of low-priced items. Current mass below $5 is 60%, previously 75% in the same partition and 76% in recent history. The number of prices ≥ $100 stays at ten. The policy allows a shape warning, holds on tail changes and rejects duplicate keys, invalid prices and unit discrepancies.

```sh
target/release/sketchy gate < examples/wap/audit.json
target/release/sketchy gate release < examples/wap/release.json
```

The first request returns `pass` with a warning. The second [release fixture](../examples/wap/release.json) returns `reject` and exits nonzero. Each individual output passes. Three payment keys lack matching orders. That discrepancy is decisive. The numbers here are fixtures. In a real run calculate violations with an independent outer join or anti-join over the same sealed revisions and business key, along with duplicate and null-key checks. For example, this query requires unique non-null order IDs, compatible tenant keys, and payment rows that must link to this particular order population.

```sql
SELECT COUNT(*) AS orphan_payment_keys
FROM staged_payments p
WHERE NOT EXISTS (
  SELECT 1 FROM staged_orders o
  WHERE o.tenant_id = p.tenant_id AND o.order_id = p.order_id
)
```

This contract would be inappropriate if payments legitimately arrive before orders. Use a closed settlement cohort or explicit grace period. For partial updates check both the changed slice and the resulting reader-visible state. Ten erroneous rows out of 100 incoming lines can vanish inside a billion-row table. A patch alone may look fine while breaking an invariant against existing rows.

## Producer and publisher responsibilities

1. The writer obtains the published head and its monotone generation, writes privately and seals an immutable candidate. Preserve provenance, input revisions, exact changed partitions including deletes, schema, currency, grain and closure receipts. A branch name, timestamp or histogram is insufficient identity. Require stable numeric units or integer minor units for money checks.
2. A trusted collector profiles the candidate, optional same-tick published population and earlier approved history. For `append`, omit `published`. For `replace`, include it. Every contract series needs a matching candidate. Use the independent `expected_rows` for the affected scope. Use separate audits for different grains. Supply only completed check results. A missing count must stay absent. Never convert an error to zero.
3. A policy owner supplies the contract independently of the draft author. Each field sets the maximum allowed nulls and invalids, a drift policy and handling of review-only breaches. Named limits are absolute maximum counts of violations from upstream tests. A minimal contract here needs a named check. Compare the approved policy digest with the receipt. In production sign or authenticate the entire evidence envelope, including source receipts and engine version. Restrict who can certify completeness.
4. Run the [Rust audit](../src/wap.rs). Unexpected keys, malformed inputs, mismatched layouts, out-of-order ticks and transport failures must stop the orchestrator. The CLI `gate` returns success only for a pass. It emits a JSON receipt for valid requests even when blocked. `call audit`, HTTP 200 and successful MCP transport mean that evaluation succeeded. Inspect `verdict`. Keep the entire evidence and decision under the run identity.
5. A trusted publisher independently fetches the current revisions and approved policy. It can submit `{audit,audit_id,current}` to `recheck`, where `current` has the fields of the original `identity`. Recompute with the exact original request. Require `eligible=true`. Check expiry, supersession, revocation, candidate closure and the publisher's own expected scope. Repeat the identity and generation checks at the atomic visibility change. A separate preflight cannot protect against a later write.
6. For a release, supply `base_commit`, `candidate_commit`, a manifest of required identities, audits keyed by the same aliases, and independent cross-table check limits and counts. Recompute `audit_release` on the same trusted envelope and compare the release ID. Verify the actual catalog diff against the manifest and commit the entire group under one guarded operation. If the backend cannot do this, publish a shared versioned manifest that every reader pins, or hold. A sequence of table swaps leaves an inconsistent interval.
7. On uncertain commit, read the authoritative receipt ledger before retrying. A rollback is a fresh publication with a new generation. A failed candidate never enters the approved historical baseline. Monitor the last successful publish time of each feed, both from the publisher and from the consumer. Alert the owner on deadline risk independently of a series opening.

## Decision semantics

| Outcome | Evidence | Pipeline behavior |
|---|---|---|
| `reject` | Confirmed violation of a named limit, row manifest, max nulls or max invalids, or a rejected release member | Preserve the prior head. Quarantine evidence. Correct upstream and create a fresh candidate. |
| `hold` | Missing or unsupported evidence, stale manifest, insufficient reference, absent immediate predecessor, active incident, incident-rule breach even before persistence, configured review hold or replacement shape limit | Keep candidate isolated. Recollect or investigate. Escalate if freshness or business impact warrants it. |
| `pass` | All required checks supplied and within limits, sufficient support, no holds. A warning may remain. | Eligible for a separate guarded promotion by a trusted publisher. |

A new table needs a reviewed backfill for the configured training slots. The gate has no automatic bootstrap bypass. A hard check can reject during warmup. Already adjudicated business changes should receive a versioned contract and a new, reviewed reference. Never keep retrying a rejected candidate as training data. Checks like `joint`, `gradual` and `mix` are diagnostic calls. They have no automatic effect on the WAP gate.

The receipt IDs are deterministic SHA-256 values over typed inputs using this Rust implementation and the verdict. The policy digest covers the contract. Keep numeric representations and field order stable, use unique JSON keys, and record the engine build. HTTP and CLI operation readers reject duplicate keys. MCP clients and the SDK may turn JSON into a map before the operation runs. None of these hashes is a signature, query attestation, proof of immutability, or permission to publish. The process has no credentials to publish. An untrusted model can submit an imaginary passing audit and therefore cannot be the approval authority.

## Why an exact candidate matters

In the [Iceberg experiment](wap-iceberg.md), a branch totaling 12 passed inspection. A late append changed that total to 8,012. Spark's name-based promotion published the later state. The REST experiment then checked a protected generation tag alongside the two references. It rejected a stale approval even after the main pointer returned to the old snapshot. The [database fixtures](wap-databases.md) also exercised competing writers. These are experiments on isolated local systems. See [Snowflake, BigQuery and streaming](wap-warehouses.md) for proposed publication protocols and their different consistency boundaries.

The [WAP regression suite](../tests/wap.rs) covers release completeness, changed approvals, policy revisions, generation, rows, horizon, first-breach holds and malformed inputs. Start rollout with advisory results, compare with owner decisions, validate hard contracts first, and keep uncalibrated statistical signals out of the blocking path.
