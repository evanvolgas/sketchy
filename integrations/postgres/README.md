# Publish only the audited PostgreSQL revision

What if a job checks the right prices on the wrong table? The collector can pass. The [SQL guard](guard.sql) compares the measured digest to the sealed draft and keeps the old revision visible.

## Run the pilot

Use Rust, Bash, Docker, jq and OpenSSL from the repository root. Both scripts require a local `postgres:17` image. The [pilot](pilot.sh) starts a disposable database on loopback with temporary passwords and removes it on exit.

```sh
docker pull postgres:17
cargo build --locked --release
out=$(mktemp -d)/pilot
bash integrations/postgres/pilot.sh "$out"
jq -c '{scenario,verdict,decision,visible}' "$out/summary.jsonl"
```

| Case | Collector | Guard | Reader sees |
|---|---|---|---|
| Two swapped prices | Reject | Records verdict | `old`, generation 8 |
| Writer still working | Hold | Records verdict | `old`, generation 8 |
| Measured the wrong view | Pass | `identity_mismatch` | `old`, generation 8 |
| Correct revision | Pass | Publishes once | `good`, generation 9 |

The script expects blocked decisions on stderr. For rollback, policy rotation, revocation and concurrent retries, run the [protocol tests](check.sh) separately.

```sh
bash integrations/postgres/check.sh
```

Expect `Applied generation 9 once, reader sees exactly 1000 rows`.

## How the guard works

1. An authority approves the policy and starting revision. A separate writer calls `stage` to seal an immutable draft for application roles. Pin the revision explicitly because several drafts can share a window.
2. The auditor commits `begin_audit` **before collection**. This reservation supersedes prior attempts for the scope. The guard seals orders sorted by ID and price, preserving duplicates to match the collector. An observer reads the candidate and independent ledger in one read-only snapshot.
3. The auditor commits `decide` with the fresh receipt. `recorded` acknowledges storage only. Commit even a returned `conflict` or `identity_mismatch` to persist the revocation. Rolling back can leave the earlier pass live. Only the reserving login can decide. A `wrong_auditor` response leaves any earlier pass live. For disputed evidence, commit an explicit revocation and check visibility. Stop on any error, hold or reject. Use `revoke_audit` to cancel an active attempt.
4. On a pass, a separate publisher calls `publish` in a short Read Committed transaction. The guard locks the head, checks identity, policy, generation and expiry, then updates the head and publication record together. Wait for commit. On `already_applied`, have the observer verify the current head and generation. A reader can query `sk_guard.published`.

Every policy update cancels the active attempt, even if the old policy returns. To restore earlier data, audit that revision again.

## Who approved the release?

In the disposable database, an observer can trace each committed publication back to the sealed input, policy approval and decision. A rollback leaves no publication row. Keep the original receipt for retries. A changed JSONB rendering, even `1000.0` in place of `1000`, can revoke an active decision with the same audit ID and verdict.

```sql
SELECT p.dataset, p.scope, p.generation, a.candidate, r.digest, r.staged_by,
       a.policy_generation, a.policy_digest, z.approved_by, a.started_by,
       a.audit_id, a.receipt_digest, a.decided_by, p.published_by, p.published_at
FROM sk_guard.publications p
JOIN sk_guard.attempts a USING (dataset, scope, attempt)
JOIN sk_guard.authorizations z USING (dataset, scope, policy_generation, policy_digest)
JOIN sk_guard.revisions r ON (r.dataset,r.scope,r.revision) = (a.dataset,a.scope,a.candidate);
```

The publication transaction checks four distinct login role IDs for staging, policy approval, audit and publication. [Switching roles](https://www.postgresql.org/docs/17/sql-set-role.html) or renaming a login does not give it another ID. The authority can bootstrap the initial head separately. Protect that privilege.

The [session user](https://www.postgresql.org/docs/17/functions-info.html) identifies the database login. Shared credentials hide the human or service behind them. The protocol test uses distinct logins. The pilot simulates separate identities using an admin driver with `SET SESSION AUTHORIZATION`. Database administrators can alter the record. Keep full evidence in an independently protected store. To compare a retained receipt inside the same PostgreSQL version, hash its JSONB rendering with `encode(sha256(convert_to(receipt::jsonb::text,'UTF8')),'hex')`.

This single-output PostgreSQL fingerprint uses a different encoding from the multi-output `audit_release.receipt_digest`. Never substitute one for the other.

## Limits

This single-scope fixture uses an admin test driver. Separate authenticated roles in deployment. Protect the audit transport and retain full receipts privately. Receipts are unsigned. The protocol tests use generic `gate` receipts without the [PostgreSQL collector’s](../pilot/README.md) attempt binding and policy digest. Keep the two paths separate.

Expiry is checked under lock, so commit can occur later. Allow time before reader deadlines. The fixture hashes up to 8,000,000 bytes of rendered UTF-8 JSONB ordered by `order_id, price_cents`. Larger batches need immutable storage and a verified manifest. This example provides no tenant isolation or multi-output commit.
