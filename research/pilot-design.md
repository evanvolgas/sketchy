# An owner trial for one scheduled release

**Start with a private orders table, a customer-run Rust job and an existing publisher.** Ask the owner of the orders export and the person who controls visibility to identify a release that went wrong, a legitimate promotion and the latest time readers can tolerate yesterday's data. If the team cannot isolate the draft or independently establish correct amounts, the demonstration cannot establish that this feed is safe to publish.

The [six synthetic dbt cases](positioning.md) give the strongest counterargument to buying a product. A short artifact check plus an independent post-build join made the same ship-or-stop decisions. The trial should identify whether Sketchy reduces the time to investigate, maintain or recover a release. Preventing a stale approval from taking effect also counts, provided the comparison uses the team's actual publisher.

## Install the minimum

Run [the integrated rehearsal](../integrations/pilot/demo.sh) in a disposable environment. It stages six dbt outputs, checks the rows and uses [the SQL guard](../integrations/pilot/guard.sh) to change the reader pointer only for the valid build. The [standalone PostgreSQL example](../integrations/postgres/pilot.sh) separately exercises replacement of an existing partition without dbt.

For the owner trial, keep the existing release process authoritative and record proposed actions only. Put one step in the scheduled job. The [example job](../integrations/pilot/orders.json) defines one numeric field, one order key, a tick, two historical controls and an independent ledger. Use a new output directory for every attempt. The following fragment assumes a trusted orchestrator has already sealed the draft, captured the dbt process result and invocation ID, prepared the files and set the read-only connection in the job environment.

```bash
set -euo pipefail
umask 077
status=0
sketchy pg-audit "$job" "$test_policy" "$dbt_target" "$dbt_exit" \
  > "$attempt_dir/receipt.json" || status=$?
if [[ "$status" == 0 ]] && jq -e --arg policy "$approved" \
  '.verdict == "pass" and .identity.policy_digest == $policy' \
  "$attempt_dir/receipt.json" >/dev/null; then
  echo "Eligible for a publisher check"
else
  echo "Review or failed collection"
fi
```

This is a shadow log. Its own shell exit status conveys no approval. The [collector](../src/pg.rs) runs the [dbt review](../src/dbt.rs) internally. Skip a second artifact scan. Keep raw dbt artifacts in the job's trust boundary. Grant the collector only the required source reads. Use the [MCP and API](api.md) for investigation.

## What must agree at publication

| Actor | Responsibility | Failure response |
|---|---|---|
| Builder and source owner | Write an isolated, single-tick draft. Seal it, retain the tested materialization, verify expected rows and source finality outside the draft. | If the table is mutable, evidence is partial or a ledger view reads the draft itself, keep the trial advisory. |
| Policy authority | Approve the test inventory, reviewed SQL pins where applicable, collector mapping, allowed baseline windows, source versions and execution identity independently of the build. | Refuse unexpected configuration, source or calendar changes. Treat approval restoration as a new generation. |
| Auditor | Reserve an attempt before measurement. Bind its ID, the dbt invocation, immutable input manifest and fresh receipt in a trusted job record. Capture nonzero status and valid holds and rejects separately from missing output. | Reject an expired or superseded attempt. Repeat collection on a new reservation. |
| Publisher | Under the visibility lock, recheck the exact candidate, base generation, active attempt, policy generation, pass and expiry. Commit the new pointer and publication record together. | Leave the last verified revision available. If the response is lost, look up the recorded attempt, retry the same publication idempotently and verify the current head separately. |
| Scheduler and owner | Record one observation per scheduled tick, including failed jobs. Record publication only after independent confirmation. | Use a separate watchdog for silent jobs. Page proposals depend on reader impact or time since verified health. Never infer recovery from a passing draft. |

The [guard](../integrations/postgres/guard.sql) serializes one dataset and scope. By default it checks the collector's attempt ID against the reservation. This stops unchanged old receipts. An auditor able to fabricate evidence can still lie, so authenticate that job. Allow time between the expiry check and commit. Reverting after commit requires a new guarded change.

### Two policy identities

- The [manual control test](../integrations/postgres/check.sh) uses the [generic gate](../src/wap.rs) and the contract digest tagged `sketchy-contract-v1`. Its example digest begins `3d7dfe09`. It explicitly disables attempt matching because a generic gate receipt has no collector attempt ID. Keep that exception confined to the fixture.
- The [collector test](../integrations/postgres/pilot.sh) uses `sketchy-pg-policy-v1`. The same field contract plus source mapping and collector identity gives `c4efd531` in that fixture. Compute the full approved value with `sketchy pg-policy JOB.json [POLICY.json]` from independently reviewed files. Store it under the authority's control. Never enroll the digest from an incoming receipt.

The [dbt pilot](../integrations/pilot/approved.json) preapproves each staging schema separately. Offline, reversing the test order or changing the invocation ID preserved the valid policy digest (`3b238297` prefix). Removing one required test changed it to `d132c88d`. Changing a training tick preserved it. Enforce the historical calendar and source versions separately. The collector binds execution evidence into the audit ID. Generic `recheck` cannot reproduce this identity.

## Bound the cost before committing

The [PostgreSQL implementation](../src/pg.rs) accepts at most 100,000 draft rows and 256 training windows. With dbt it expects an ordinary permanent table containing exactly the three integer columns. The [reference guard](../integrations/postgres/README.md) separately caps the serialized JSONB batch at 8,000,000 bytes. Test both limits. The 90-second collector timeout covers the database operation. It excludes upstream dbt work, artifact review, publication and downstream visibility checks.

For a complete append, a first sizing estimate counts four visits to the candidate rows (scope including range, grouped reconciliation, ordered digest and histogram), one to the ledger, and one per historical window. Range and histogram share a query for up to 16 history ticks. Replacements add one grouped query on the published scope. With effective tick pruning this gives roughly `4N + L + ΣH + P` row visits per attempt. Here N is the candidate count, L is the ledger size, H the rows per control and P the published count, zero on append. This model describes logical work. A view, absent pruning, a sort spill or repeated queries can change physical cost dramatically.

For illustration, 10,000 rows on each side and two equal controls give 70,000 visits per append. One hourly scope for 30 days with 5% extra attempts gives 756 attempts and 52.92 million visits. Multiply by independently audited scopes. Measure actual bytes, lock waits, temporary storage, p95 elapsed time, missed deadlines and review minutes. Add one-time setup hours and ongoing support to the source cost. Compare retries individually for compute and grouped by outage for attention.

## Stop or expand

Keep the [journal](../src/journal.rs) local and optional. If it fails, preserve the publication record and reconstruct the missing observation sequence before resuming. Identical retries are safe. Conflicting observations require investigation. Its event IDs cannot prove message delivery. Score [proposed interruptions](attention.md) against independently labeled periods and retain unreviewed coverage explicitly.

Freeze budgets before the comparison. Count harmful passes, healthy blocks, missing evidence, late minutes and interruptions per owner. Review a sample of quiet releases. Require a later evaluation period and separate synthetic drills. Keep the simpler script if it meets the same limits with less effort.

Defer an extension, hosted scheduler, notification service and frontend. Add [dbt macros](dbt-path.md) when recurring setup dominates. Consider [PostgreSQL-specific optimization](postgres-path.md) when source work dominates. The [Snowflake bridge](snowflake-path.md) has offline checks only. First trial a customer-run query and a signed-off release procedure there. Keep MySQL, BigQuery, Iceberg and streams on independent shadow tracks until each source can establish finality, immutable identity and a verified visibility change.
