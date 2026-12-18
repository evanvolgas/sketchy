# From staged rows to a visible PostgreSQL revision

**Two swapped prices produced identical distribution evidence and a rejected release.** The [integration test](../tests/publication.rs) sends profiles computed by PostgreSQL 17 to the real Rust gate. The database then decides whether to publish the exact revision named by that audit. A reader can see the previous or approved revision through a stable view.

## Reproduce

Use a local Docker daemon with the `postgres:17` image cached. The test is ignored by default. It starts an isolated container with no network, host ports, bind mounts or external database credentials. A drop guard removes the container on return or ordinary test panic.

```sh
cargo test --locked --test publication -- --ignored
```

The test uses the schema and publication function from [postgres.sql](../examples/wap/postgres.sql), skipping the sample rows and placeholder verdicts. It loads the contract from [audit.json](../examples/wap/audit.json), replacing all example profiles, controls and revision references with data from the fixture.

## What crosses each boundary

1. **Write.** The fixture generates a 1,000-item price ledger, two historical windows and private immutable revisions for tick 42. Each revision is a byte string containing ordered item IDs and prices. PostgreSQL views expand these into rows. A reader starts on revision `old`, generation 8, with item 1 priced at $1. The test verifies that this role cannot select staged rows.
2. **Audit.** A local runner uses [Plan::query and Plan::decode](../src/sql.rs) for the history, published revision and staged candidate. It counts duplicate IDs, gets the expected row count from the ledger and reconciles item prices with a full join on ID. A separate [sketchy gate process](../src/main.rs) receives aggregates and audit metadata. The test compares its entire receipt with [Audit::run](../src/wap.rs) and checks that only a pass returns a successful exit status. The auditor role stores the decision and identity fields in PostgreSQL.
3. **Publish.** A publisher role without direct update rights on the head calls the guarded function in a transaction. The function checks a passing audit, scope, revision names, generation, SHA-256 of the stored candidate bytes and the approved policy digest. It changes the visible head and records the successful publication together. The test reads the public view through fresh database connections.

## Observed decisions

Both the correct and swapped candidates have 750 items under $5, 240 from $5 up to $100 and 10 at or above $100. Swapping the $2 and $120 prices on items 1 and 1,000 preserves every bin, the total and every price quantile. The ledger comparison identifies both mismatches. The test asserts equality of the complete per-field gate results between those candidates.

| Attempt | Rust audit | Publisher outcome |
|---|---|---|
| Swapped prices | Reject, two violations | Held |
| Missing reconciliation result | Hold | Held |
| Correct rows with a different candidate’s digest | Pass | Held because the stored payload hash differs |
| Swapped revision with a good revision’s audit ID | Good revision passed | Held because the candidate identity differs |
| Good revision after the approved policy digest changes | Pass under the earlier policy | Held until the fixture restores that policy |
| Good revision under the expected policy | Pass | Applied once. The reader sees generation 9 and $2 for item 1 |
| Another passing candidate based on generation 8 | Pass | Held because the published head has advanced |
| Retry of the successful release | Pass | Already applied. Generation stays 9 with one publication receipt |

The fixture invokes the publisher even after blocked gates to test database enforcement. In a pipeline stop on a failed command, absent receipt, hold or reject.

## Limits

The fixture tests the handoff for one partition in one database. It uses local administrative connections switching between roles, synthetic source data and a trusted audit runner. Its ledger is a controlled oracle. A production ledger needs its own provenance, completeness and version checks. If both streams contain the same upstream error this reconciliation can pass. A digest cannot authenticate an auditor. The wrong-digest test demonstrates why the publisher must check the content itself.

The inline payload keeps whole-revision immutability practical for this small example. Use sealed manifests and bounded transactions for large tables. The fixture lacks approval expiry, revocation and a separate policy generation, so restoring a previous policy digest can revive an older approval. See [the database design and concurrency tests](wap-databases.md) for further constraints. A production publisher also needs a freshness deadline for readers left on an old approved revision.
