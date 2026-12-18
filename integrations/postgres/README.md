# Can an old passing audit still publish?

A day of orders is wrong, a replacement passes its checks and then the policy changes. When the policy changes back, a matching hash alone would let the old approval through. The [PostgreSQL guard](guard.sql) gives each audit attempt and each policy update its own generation, checks expiry and revocation, and updates the visible revision and publication record in one transaction.

This is an optional **one-scope reference implementation for a disposable database**. A team can run the Rust gate against precomputed counts without installing any of this SQL. The [product analysis](../../research/postgres-path.md) explains the rollout choices.

## Run the full PostgreSQL pilot

The [pilot](pilot.sh) runs the [Rust PostgreSQL collector](../../src/pg.rs), records its decision and commits the correction. Use Bash, jq, Docker, OpenSSL and Rust with the local `postgres:17` image. From the repository root, choose a new output directory.

```sh
cargo build --locked --release
out=$(mktemp -d)/pilot
SKETCHY_BIN="$PWD/target/release/sketchy" bash integrations/postgres/pilot.sh "$out"
cat "$out/summary.jsonl"
```

The script starts a fresh database bound to a random IPv4 loopback port. It generates temporary passwords, creates an observer login, and removes the container on exit. The local connection uses `sslmode=disable` on loopback. The observer cannot record its own verdict or publish. Separate SQL roles handle recording and publication through the test driver. The CLI gets the connection string through the environment for that process only. Each case writes a synthetic job and receipt, plus one summary row. The two expected nonzero CLI outcomes print blocking messages to stderr. The script itself should return zero after verifying these results.

| Case | Collector | Guard | Visible revision |
|---|---|---|---|
| Two swapped prices | Reject, two mismatches | Recorded, no publish call | `old`, generation 8 |
| Writer did not confirm completion | Hold | Recorded, no publish call | `old`, generation 8 |
| Request names the bad revision but measures the good view | Pass | Digest mismatch cancels the attempt | `old`, generation 8 |
| Correct request for corrected revision | Pass | Applied once | `good`, generation 9 |

See [the recorded summary](observed.jsonl) from PostgreSQL 17.12. The misdirected request is deliberate. A successful collector result proves properties of the rows the runner actually saw. The guard independently compares the sealed revision's digest, so applying that pass to another batch fails. Production integrations need the same check at the point of visibility.

The PostgreSQL collector binds its policy digest to source roles, relation mappings and the optional dbt contract. Its audit ID covers the database-issued attempt. The pilot deliberately reuses a receipt under a different attempt and expects an identity mismatch. The lower-level manual protocol below accepts generic `gate` receipts and opts out of the collector attempt field. It uses a different policy digest.

## Exercise the protocol separately

From the repository root, with Bash, jq, Docker, Rust and the `postgres:17` Docker image already available, run the following commands.

```sh
cargo build --release --locked
bash integrations/postgres/check.sh
```

The [protocol test driver](check.sh) creates a private disposable PostgreSQL instance without host mounts, exposed ports or a network. It uses `SET ROLE` from a local admin session to test privileges. It calls the compiled Rust CLI to plan and decode the SQL profiles and run the gate. Two expected blocking decisions print errors to stderr. The test checks their status and verdict before continuing. Any unexpected assertion or query failure stops the script. The last line confirms a single publication of generation 9.

For the pilot, the existing [single-scope receipt](../../src/wap.rs) is the interface. This guard accepts the JSON result of `sketchy gate`. A multi-output `gate release` needs one shared release head and an independently authorized cross-output policy.

## What the test does

| Component | Purpose |
|---|---|
| [roles.sql](roles.sql) | Creates separate group roles without logins in a fresh cluster. |
| [guard.sql](guard.sql) | Installs restricted functions, immutable drafts for application roles, one head per scope, audit attempts, publication records and a stable reader view. |
| [fixture.sql](fixture.sql) | Creates an independent synthetic ledger, approved-history fixtures at ticks 40 and 41, an initial publication and two candidate revisions at tick 42. |
| [contract.json](contract.json) | Freezes cents as the price unit, requires duplicate-key and ledger checks and defines the candidate's shape and tail rules. The expected policy digest is pinned independently in the test driver. |
| [coverage.sql](coverage.sql) | Creates a separate, deliberately filtered copy of the ledger. Used only for the visibility test. |

All fixture views named `sk_guard.orders_history`, `orders_current`, `orders_swapped` and `orders_good` return `window_id`, `order_id` and `price_cents` as bigints. The latter two pin distinct revisions of the same tick. A query over all private rows with only `window_id=42` would combine **three versions of the same logical batch**. Pin dataset, scope and revision. `orders_current` follows the visible head. `sk_guard.published` is the only view available to the reader.

## Hand-off protocol

Use separate authenticated connections for the roles in a deployment. The test script runs only constant fixture queries and uses psql's quoted variables for receipts. Do not generate object names directly from external text.

1. **Provision.** An independent operator verifies the seed revision and approved policy. The authority calls `sk_guard.bootstrap(dataset, scope, revision, generation, policy_digest, ttl_seconds)`. The example starts on `orders/day42`, revision `old`, generation 8 with a five-minute validity period.
2. **Stage.** The writer calls `sk_guard.stage(dataset, scope, revision, tick, payload)`. A retry with the same sealed representation returns its digest. A different payload or tick using an existing name fails. The expected row count comes from the independent ledger.
3. **Reserve.** The trusted auditor calls `sk_guard.begin_audit(dataset, scope, candidate)` **and commits before starting collection**. The returned integer is a new attempt ID. Even a pending attempt supersedes the earlier one for this scope. A rolled-back reservation cannot displace anything. Never continue after a failed reservation. A lost reply can be reconciled against the active attempt or superseded with a fresh reservation.
4. **Measure.** The observer reads `sk_guard.heads`, `sk_guard.attempts`, the relevant revision metadata, prior profiles and trusted checks. It confirms the reserved identity, tick and scope against the intended source. In production, use a [short read-only consistent snapshot](https://www.postgresql.org/docs/17/sql-set-transaction.html) that sees the committed reservation. The full pilot collects in one read-only transaction. The protocol test uses separate reads while fixture inputs are static and reuses the same deterministic Rust output for selected probes. Supply only a matching, newly computed audit result to each real attempt.
5. **Record.** The trusted auditor calls `sk_guard.decide(attempt, receipt_jsonb)` and commits. `recorded` and `already_recorded` acknowledge receipt storage. Check the verdict independently. A committed identity mismatch or contradictory retry revokes the active attempt. A failed collection or SQL error must stop the job. The auditor or authority can call `sk_guard.revoke_audit(attempt)` in a separate committed transaction while the attempt is still active.
6. **Publish.** Only after a fresh pass, the publisher calls `sk_guard.publish(dataset, scope, candidate, attempt, audit_id)` in a single short Read Committed transaction. A lock on the head serializes competing decisions for the same scope. The publisher must wait for commit. `applied` advances the generation once. `already_applied` acknowledges a historical success, so read the current head to check whether it is still visible. Any other result blocks promotion. The fixture deliberately sends blocked attempts to the publisher to exercise its second line of enforcement.
7. **Rotate.** The authority calls `sk_guard.configure(dataset, scope, policy_digest, ttl_seconds)` to change the policy or deadline. Each update increments a generation and cancels any active attempt. To restore previously published data, submit the desired revision for a new audit against the current generation.

## Boundaries

- **Authentication and trust.** The guard trusts the auditor role to obtain, authenticate and correlate fresh evidence with the reserved attempt. The Rust receipt is deterministic and contains no database nonce or signature. Re-using an old identical receipt under a newly reserved ID cannot be distinguished from fresh evidence by SQL alone. Protect the roles and audit transport. A policy digest covers the Rust contract, while collector SQL, manifest authority, policy selection and effective dates require separate governance. The database stores identifiers and verdicts. Keep full receipts in an access-controlled audit log.
- **Timing.** The guard checks [database wall time](https://www.postgresql.org/docs/17/functions-datetime.html) after locking the head. It verifies eligibility at decision time. Commit can happen later. Configure short timeouts, a clock health check and time to spare before consumer deadlines. Concurrent publication and revocation serialize in lock order. A committed publication requires a new revision to undo. The validity interval is separate from a consumer freshness promise.
- **Storage.** The teaching fixture accepts up to 8,000,000 bytes of rendered PostgreSQL JSONB text in a UTF-8 database. It hashes those bytes after [JSONB normalization](https://www.postgresql.org/docs/17/datatype-json.html) and expands the typed order fields with [jsonb_to_recordset](https://www.postgresql.org/docs/17/functions-json.html). For compatibility with the Rust collector, order the array by `order_id, price_cents` ascending. It hashes the same fields in that order, so an unsorted array can result in a held release. This is a database-local example of a sealed batch. Large inputs should use immutable native storage, a verified manifest and independently versioned source checks. Require exact integer representations and versioned schema semantics.
- **Permissions.** The non-login owner, narrow grants, fixed search path and transaction-local installation follow PostgreSQL's [security-definer guidance](https://www.postgresql.org/docs/17/sql-createfunction.html). These are single-trust-domain examples. The observer sees all staged inputs. There is no tenant-level policy, owner-proof immutability, migration or retention system, monitoring service or delivery worker. Production installation requires a separate review.
