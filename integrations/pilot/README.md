# Would you release these orders?

This pilot takes six private dbt builds all the way to a PostgreSQL publication decision. Two prices move **after the tests pass**. The row count, price histogram, dbt exit code and test results all look fine. An independent join on order ID finds both wrong amounts. The consumer keeps the previous release until the correction passes.

## Start small

From the workspace root, run the offline demonstration. It needs neither database access nor dbt. It replays the relevant fields from a real synthetic dbt build and recomputes the swap and correction in memory. This is a demonstration, so expected rejections do not cause the demo command to fail.

```sh
cargo build --locked --release
target/release/sketchy demo
```

For the full rehearsal, use a trusted machine with Docker, Bash, jq, OpenSSL, uv and an available PostgreSQL 17 image. The script runs dbt Core and its PostgreSQL adapter in an isolated environment. It may fetch packages. It generates temporary credentials, binds a fresh disposable database to a random loopback port and cleans up the container. Use a new output directory. The output contains synthetic SQL and dbt logs. No existing database, real customers or notification provider are involved.

```sh
work=$(mktemp -d)
bash integrations/pilot/demo.sh "$work/builds"
cat "$work/builds/publications.jsonl"
jq '{verdict,violations,collection}' "$work/builds/changed/receipt.json"
```

The **harness** exits successfully if all six outcomes match. Each individual `pg-audit` rejects publication with a nonzero exit on a hold, reject or execution failure. Do not pipe it directly to a formatter in a release job. Capture its status and JSON separately. A zero exit from `call` means the calculation completed. The gate commands additionally enforce the verdict.

| Synthetic draft | dbt exit | Artifact review | Live audit | Guarded reader |
|---|---:|---|---|---|
| Two incorrect prices at build time | 1 | Reject | Reject | Previous version |
| Required test omitted | 0 | Hold | Hold | Previous version |
| Schema-only build, zero rows | 0 | Hold | Reject | Previous version |
| Two prices exchanged after green tests | 0 | Pass | Reject | Previous version |
| Test computation excludes the two incorrect prices | 0 | Hold | Reject | Previous version |
| Corrected, fully checked table | 0 | Pass | Pass | New version |

## What the pilot connects

1. [dbt](../dbt/demo.sh) materializes a table in a new private schema. The job captures the invocation ID separately from the dbt event stream. The named model and expected test list come from the fixture. It removes builder access before the independent audit.
2. [The orchestration script](guard.sh) freezes an ordered copy under a known revision. A database authority configures the reviewed policy digest from [approved.json](approved.json). It issues a fresh attempt before collection.
3. [The Rust runner](../../src/pg.rs) checks the artifacts and inspects the table through the read-only auditor role. It computes counts, verifies key uniqueness, compares every amount with an independent ledger, and hashes the measured key/value rows. Only aggregate results and identifiers leave the database in this path.
4. [The SQL guard](../postgres/guard.sql) accepts a result from a separate trusted auditor. It verifies the captured candidate, base generation, attempt and policy. A separate publisher switches the head only on an active unexpired pass. The rehearsal checks the `sk_guard.published` reader view after every attempt. This view is distinct from the static `published.orders` seed table. The assignment of multiple roles through one administrative test driver is only for isolated testing.

The [standalone PostgreSQL test](../postgres/README.md) additionally exercises a collector reading the wrong draft, concurrency, rollback, revocation and retry. The optional [pressure test](pressure.sh) exercises artifact and table consistency.

## Use the collector in an existing job

Start from [orders.json](orders.json). The bounded pilot supports one integer key, one integer business value and an integer window ID. A dbt target must be an ordinary permanent table with exactly those three columns. The digest covers the key/value projection ordered by key then value, serialized as a PostgreSQL JSONB array and hashed as UTF-8. The tick and candidate revision are separate identity fields. Additional columns of a non-dbt view are outside that projection. Use a matching immutable source and publish exactly the reviewed projection.

Use a different job and credentials for the publisher. Keep `SKETCHY_PG_DSN` in the read-only job's environment. The default PostgreSQL connection requires TLS and verifies the server against native roots. `sslmode=disable` is restricted to explicit loopback IPs. The runner restricts session options, identifiers and role/database identity. It uses one read-only repeatable-read transaction with a two-second lock timeout, fifteen-second statement timeout, twenty-second idle transaction timeout and ninety-second overall database timeout. PostgreSQL [transaction modes](https://www.postgresql.org/docs/current/sql-set-transaction.html) and [row security](https://www.postgresql.org/docs/current/ddl-rowsecurity.html) cannot verify independence of a curated view or upstream source. The runner requests an error if a row security policy would filter a direct scan.

For jobs with dbt, independently approve the list of tests, relation mapping and any compiled SQL pins. The [artifact contract](../../src/dbt.rs) targets the dbt Core PostgreSQL versions tested here, manifest v12 and run results v6. It requires simple identifiers, a table model, direct tests using unfiltered count(*) and a fresh invocation ID. Standard `dbt build` output may include secrets or source SQL. Run `dbt-check` locally. Send only reviewed small artifacts through an agent.

```sh
# Review before use. Supply your own independently approved job and test policy.
sketchy pg-policy job.json required-tests.json
# The orchestrator supplies the captured dbt exit status, target and job attempt.
if sketchy pg-audit job.json required-tests.json "$target" "$dbt_exit" > receipt.json; then
  jq -e '.verdict=="pass"' receipt.json
else
  echo 'Keep the previous release visible' >&2
  exit 1
fi
```

The command above stops at review. A trusted coordinator must still deliver that receipt under the correct attempt and recheck authorization at commit. Use a new receipt file per attempt and keep the complete evidence for reconciliation. For a non-dbt job, remove the `dbt_build` limit and omit all three dbt arguments. The two mandatory exact checks are `duplicate_keys` and `unit_mismatches`, both with limit zero. The second counts mismatched, absent, ambiguous or invalid keys across the two sides. A fully trusted history manifest and publication proof remain the caller's responsibility. A separately named ledger can be wrong or even derive from the draft.

### Find the source of a mismatch

Look at `collection.differences`. Each mismatching key group contributes to one count. Null keys form one group per affected side. A key found on just one side is either missing from the draft or extra in the draft. A shared key repeated on either side is ambiguous. Of the remaining unique pairs, a disagreement is either a null on exactly one side or unequal numbers. Two nulls agree for reconciliation but still face the field's null limit. The separate duplicate check counts excess draft rows and every row with a null key.

For unequal unique numeric pairs, `net_change` sums draft minus ledger and `absolute_change` sums the magnitudes. Both use the original integer unit and are exact decimal strings. These figures exclude missing, extra and ambiguous pairs. The swap has a net change of zero and 200 cents in absolute differences. This figure measures the discrepancy. Actual financial loss is unknown. The audit ID includes the breakdown. The approved policy is unchanged.

The policy digest binds the contract, database and read role, ledger, reference and published relation names, key and tick column mapping, and the dbt model, relation, test set and optional SQL pins. It excludes the invocation ID. A new staging schema changes the dbt policy digest. Preapprove the intended mapping outside the audit. Never accept a digest just because an untrusted job echoed it. The PostgreSQL receipt includes separate per-run binding to the measured revision, actual candidate relation, dbt review, ledger size, attempt and audit evidence. Do not substitute an ordinary `gate` digest or use the generic `recheck` for this collector. The guard must verify the scoped identity.

**Limits.** For this pilot the sealed candidate is capped at 100,000 rows because computing its ordered digest materializes the JSON representation. History accepts at most 256 named ticks. The collector counts ranges, missing values and histogram bins in one grouped query per 16 requested ticks. A count disagreement or out-of-range integer stops the audit. See the [paired measurements](../../research/paired.md). A large warehouse should use immutable native versions and a trusted content manifest. Benchmark the scans, reconciliation join, hashing and commit together. No service is installed or activated. Production credentials, trusted policy distribution, source closure, monitoring of missing jobs, rollback and operational ownership remain integration work.

## Would anyone be interrupted?

The [observer](visible.sql) checks the publisher's facts about which revision is visible. There are six attempts for the same scheduled window. The [journal example](observe.sh) records just the final observation and previews a different outcome in which the swapped prices persisted. In that case one owner message would be proposed. See [the readback commands](../../research/journal.md#connect-a-real-release). The demonstration assumes healthy monitoring and no reader impact. It sends nothing.

## Wait for a control that is still catching up

If the ledger is refreshed separately, a disagreement can mean that it is too early to compare. The optional `ledger_guard` requires a specific closed version in the same read snapshot. For example, an independently approved job can include the following field.

```json
{"ledger_guard":{"manifest":"input.closes","version":2}}
```

The source owner maintains a control relation with `ledger text` (the fully qualified job name), `tick bigint`, `version bigint`, `closed boolean` and `expected_rows bigint`. The active ledger rows have a separate `sketchy_version bigint` column. The manifest and expected version are part of the approved policy. Version changes require fresh approval. The job reads the ledger window once more to check its version stamps.

Only one closed record for this ledger and tick, the expected version, matching observed row count and the same stamp on every active row permit the exact comparison to enter the gate. A missing, ambiguous, outdated, incomplete or mismatched control produces a hold when there are no other violations. The `unit_mismatches` check is then absent and `collection.ledger_status.reason` explains why. Any `collection.differences` are provisional. Other proven failures still reject. A missing table, permissions error or incompatible schema fails execution. The unguarded path assumes the orchestrator established ledger readiness itself.

The source owner must update the active ledger and its close record consistently. A matching version does not establish that the upstream amounts are true. The [retail experiment](../../research/retail-pilot.md) tests a control that shares the defect and one that is late. See [pressure.sh](pressure.sh) for the PostgreSQL schema and edge cases.

## Test the publisher and agent together

Run [the 18-attempt cycle](cycle.sh) to include blocked drafts, delayed controls, revocation after a pass, repeated publication attempts and two separate confirmed reader incidents. The [trial log](../../research/qualification.md) covers a 90-minute run and the difference between a simulated confirmation and a real reader commit. Use a trusted machine and a new private temporary directory. The script copies the binary for the duration of the test. The readback check starts a temporary unauthenticated loopback API for the synthetic journal and stops it on exit.

```sh
cargo build --locked --release --bin sketchy --example follow
work=$(mktemp -d)
bash integrations/pilot/cycle.sh "$work/cycle"
bash integrations/pilot/follow.sh "$work/cycle" 18
bash integrations/pilot/readback.sh "$work/cycle"
```
