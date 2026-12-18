# Write, audit, publish with PostgreSQL and MySQL

**Publish an immutable revision by changing one row.** Readers select from a stable view. The writer loads a private candidate. A separate auditor evaluates the exact candidate against the visible revision, a specified policy and a completeness manifest. The publisher compares the audit identity with the current head under lock, then changes the head and records the receipt in one short transaction. A failed audit leaves readers on the previous version. Set a deadline for the *age of the last successful publication*. Keeping old data visible can otherwise conceal a stuck writer or audit.

This is a concrete alternative to replacing a day of rows in place. The [Arcodash SQL walkthrough](https://www.arcodash.com/blog/write-audit-publish-sql-postgres/) shows transactional day replacement and freshness monitoring. [AWS's WAP example](https://aws.amazon.com/blogs/big-data/build-write-audit-publish-pattern-with-apache-iceberg-branching-and-aws-glue-data-quality/) separates writer, audit and promotion using branches. The [lakeFS design discussion](https://lakefs.io/blog/how-to-implement-write-audit-publish/) asks which unit to isolate and promote. Here it is one dataset and scope, such as one sales day. Two days or two tables that must remain mutually consistent need a shared release manifest or one transaction locking all heads in a canonical order.

## Run the two examples

The [PostgreSQL script](../examples/wap/postgres.sql) and [MySQL script](../examples/wap/mysql.sql) contain DDL and synthetic fixtures. Run them once in fresh disposable databases only. They use a single admin connection to model several roles. The audit rows are fixtures, including deliberately incorrect examples. Neither script calls Sketchy, verifies signatures, nor obtains external credentials.

From the project root, with Docker running, use a subshell so cleanup runs immediately on exit. The containers have no external network, host ports or host mounts.

```sh
(
  set -eu
  pg=$(docker run --rm -d --network none -e POSTGRES_HOST_AUTH_METHOD=trust postgres:17)
  my=''
  trap 'docker rm -f "$pg" >/dev/null; if [ -n "$my" ]; then docker rm -f "$my" >/dev/null; fi' EXIT
  my=$(docker run --rm -d --network none -e MYSQL_ALLOW_EMPTY_PASSWORD=yes -e MYSQL_DATABASE=demo mysql:8.4)
  pgclient() { docker exec -i "$pg" psql -U postgres -XAtq -v ON_ERROR_STOP=1 "$@"; }
  myclient() { docker exec -i "$my" mysql -uroot --batch --raw --skip-column-names --binary-as-hex=0 demo "$@"; }
  for i in $(seq 1 120); do
    if [ "$(pgclient -c "SELECT 1 WHERE current_setting('listen_addresses') <> ''" 2>/dev/null)" = 1 ] &&
       [ "$(myclient -e "SELECT 1 WHERE @@skip_networking = 0" 2>/dev/null)" = 1 ]; then break; fi
    sleep 1
  done
  pgclient < examples/wap/postgres.sql
  myclient < examples/wap/mysql.sql
)
```

## What the publisher must check

| Check | What it prevents |
|---|---|
| Match dataset, scope, explicit candidate and audit ID | Applying a valid approval to another day or candidate |
| Require a trusted pass and current policy digest | Promoting unchecked data, a rejection or approval under retired rules |
| Recompute the candidate digest over the exact bytes | Substituting different content under a familiar name |
| Match both published revision and generation under lock | Racing another publisher or replaying an old approval after rollback |
| Commit the pointer and unique receipt together | Duplicating a successful publication after a lost reply |

The [Rust receipt](../src/wap.rs) maps to `audits` via its `identity` fields `dataset`, `scope`, `base_revision`, `base_generation`, `candidate_revision`, `candidate_digest` and `policy_digest`, plus top-level `audit_id` and `verdict`. Keep the full decision separately for investigation. The SQL fixtures use short IDs and binary SHA-256 digests. Provision the head with the independently approved Rust contract digest. The demo's hash of `rules_v1` is just a placeholder. Specify canonical bytes and decode hex using [PostgreSQL binary functions](https://www.postgresql.org/docs/17/functions-binarystring.html) or [MySQL SHA2 and UNHEX](https://dev.mysql.com/doc/refman/8.4/en/encryption-functions.html). Reject out-of-range values before insertion. PostgreSQL's demo uses a nonnegative signed bigint and MySQL's sample IDs permit up to 64 bytes.

The fixtures intentionally hash a tiny inline payload to avoid the ambiguity of a mutable staging table. The triggers reject updates and deletes on revisions, audits and receipts. For larger datasets, seal rows under an immutable, never-reused revision ID and a verified manifest. Reject **additional inserts** to a sealed revision, including late retries. Authenticate the manifest independently, including row count, partition coverage, schema, source identity, and exact content or immutable object versions. Check the short manifest digest under lock. A histogram digest alone cannot identify all row changes.

### Concurrency and retries

- PostgreSQL uses a [locking read and a conditional update](https://www.postgresql.org/docs/17/transaction-iso.html) under Read Committed. Each publication runs in its own transaction. Wait for commit before reporting success. An explicit caller rollback also removes the receipt.
- MySQL uses an [InnoDB locking read](https://dev.mysql.com/doc/refman/8.4/en/innodb-locking-reads.html) on the head. Use a dedicated connection without other pending work. The procedure starts its own transaction, rolls back on SQL exceptions and commits before reporting. [Several statements implicitly commit](https://dev.mysql.com/doc/refman/8.4/en/implicit-commit.html), including starting a transaction and many DDL statements. Keep migrations out of the publication path.
- Repeating the same request returns `already_applied` if the receipt exists. It acknowledges *historical* success. Read the head for current state. Treat a stale generation as a request for a new audit against the new parent. For deadlocks or uncertain commit responses, retry the complete operation using the original ID and an appropriate bounded backoff.
- Readers should consume only the published view. A long-running [PostgreSQL transaction](https://www.postgresql.org/docs/17/transaction-iso.html) or an [InnoDB consistent read](https://dev.mysql.com/doc/refman/8.4/en/innodb-consistent-read.html) may continue to show the previous snapshot. Use one statement or pin a consistent snapshot for a multi-query report.

### Trust boundary

The scripts assume a trusted publisher. They do not grant production permissions. Separate table ownership, writer, auditor, publisher and reader identities. Give readers only view access, following [PostgreSQL view permissions](https://www.postgresql.org/docs/17/sql-createview.html) or [MySQL view security](https://dev.mysql.com/doc/refman/8.4/en/create-view.html). Only the trusted auditor may append decisions. Keep the model client and the writer away from mutable head and receipt tables. Both procedures here use caller privileges. Deploy behind a trusted service or an audited privilege boundary following [PostgreSQL function security](https://www.postgresql.org/docs/17/sql-createfunction.html) and [MySQL procedure security](https://dev.mysql.com/doc/refman/8.4/en/create-procedure.html). Deny direct table mutation, DDL and TRUNCATE to unauthorized callers.

A digest establishes content equality. An authorized, authenticated decision establishes permission. The scripts have no expiry, revocation, supersession or source closure service. A later rejection by itself leaves an older pass usable in these examples. A production publisher must enforce one authoritative current approval per identity and check its validity under the same lock, including expiry and revocation. Persist held attempts, evidence pointers and operator overrides separately. Promote rollback through a new audit and increment generation even when the old bytes are unchanged.

## Results from the disposable runs

Tested on 2026-12-17 with PostgreSQL 17 and MySQL 8.4. Sources above accessed the same day.

| Probe | Result on both engines |
|---|---|
| Missing decision, wrong digest, wrong policy, hold, reject, wrong candidate | Six held outcomes at generation 7 |
| Publish v2, retry, then competing approval for v3 based on v1 | Applied once at generation 8, retry acknowledged, stale request held |
| Roll back to v1, retry v3 with old base generation, retry already applied v2 | Generation 9 still points to v1, only two total receipts |
| Additional direct UPDATE of v2 payload | Trigger rejected the change |
| Additional two-client race from generation 9 | One applied, one held, exactly one generation 10 receipt. PostgreSQL chose v2, MySQL chose v3 in this run |

The last two probes were run separately after loading each file. To reproduce the race, copy the `ok2` and `ok3` fixture rows into new audit IDs `race2` and `race3` with base generation 9. Issue concurrent calls from separate sessions for their matching candidates and check the receipts. Either candidate may win. This is a bounded smoke test, with no claim about crash recovery or distributed atomicity.
