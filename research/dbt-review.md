# What a passing dbt review covers

December 17, 2026 · Independent review of the [dbt checker](../src/dbt.rs), [PostgreSQL collector](../src/pg.rs) and [combined pilot](../integrations/pilot/demo.sh)

**The publisher must compare the returned policy digest against an independent approval.** The collector now distinguishes a build that omitted a required ledger test from a build that never required it. Removing the test from the agreement changes the digest. The second job can still return a pass under that weaker agreement, so accepting any successful exit would lose this protection.

## Results after the fixes

The first review found a held release that could pass after the expected test list changed while retaining the original policy digest. The [regression script](../integrations/pilot/pressure.sh) reran the six dbt cases and then replayed the artifacts against reconstructed tables in a second disposable PostgreSQL 17 database. All rows were synthetic. No production database or publisher was involved.

The table below uses abbreviated SHA-256 values for the exact fixture. The valid and omitted builds write different draft schemas. Compare the two rows within each schema to isolate the effect of the test list.

| Build | Required tests | Combined verdict | Initial policy digest | Updated policy digest |
|---|---|---|---|---|
| Valid | Uniqueness and ledger | Pass | `724600b79c8d` | `3b23829742aa` |
| Valid | Uniqueness only | Pass | `724600b79c8d` | `d132c88d68ff` |
| Ledger test omitted | Uniqueness and ledger | Hold | `724600b79c8d` | `27066214f148` |
| Ledger test omitted | Uniqueness only | Pass | `724600b79c8d` | `8c4cdf94595e` |

The regression also submitted two freshly reserved attempts for the same omitted-test draft. The PostgreSQL guard recorded the hold under the approved agreement and returned `identity_mismatch` for the pass under the shortened list. The previous release stayed visible. Both attempts had matching attempt IDs, so a stale reservation could not explain the refusal.

The updated collector computes an approval digest over the WAP contract, role, database, control relations, key and tick fields and dbt requirements. Test ordering is immaterial. The run-specific audit ID also incorporates the dbt evidence ID, candidate relation, publisher attempt and ledger count. Pinning a list of compiled statements changes the approval requirements. Approve them for the intended target before the job starts.

| Priority | Controlled change | Initial result | Follow-up |
|---|---|---|---|
| High | Add a fourth column, currency, with 100 unexpected nulls. | Byte-identical passing receipt. | Validation stopped the job with no passing receipt. The dbt pilot accepts only the three contracted integer columns. |
| High | Replace the materialized table with a view returning the same rows. | Byte-identical passing receipt. | Validation stopped the job. The dbt pilot requires a permanent ordinary table. The separate non-dbt guard fixture intentionally uses views. |
| High | Change one price, then use a view of the draft as the ledger. | Real ledger rejected the price. The circular comparison passed under the original digest. | Real ledger still rejected the price. The circular comparison passed under a different policy digest. With clean data the substituted ledger still changed the digest. |
| Medium | Report zero affected model rows over 1,000 measured rows. | Pass. | Hold for inconsistent row counts. This comparison uses a reported model count when available. A test's own result-row count is unrelated to its input population. |
| Medium | Change both copies of the test's compiled SQL to an always-empty selection. | Pass without approved pins. | Unpinned comparison still passed, with a distinct audit ID. Pins from the original baseline held the changed query and allowed the unchanged control. |
| Medium | Delete order 999 from the ledger, then independently repeat the baseline with a duplicated order 1. | Both rejected with the same audit ID because each had one disagreement. | Both rejected. The newer audit ID binds ledger counts of 999 versus 1,001, distinguishing the two receipts. |

The combined pilot also caught two wrong prices after the original tests passed but before the candidate was sealed. Altering the test failure calculation to exclude those rows produced a dbt artifact hold and a rejection based on measured prices. These are different failure mechanisms. Neither requires statistical drift to be visible.

## Reproduce

Use the dependencies listed in the [dbt rehearsal](../integrations/dbt/README.md) and run from the workspace root.

```bash
cargo build --locked --release
bash integrations/pilot/pressure.sh
```

The [script](../integrations/pilot/pressure.sh) first calls the combined pilot. The disposable PostgreSQL guard keeps the previous version visible through five failed or unverified drafts. Only the clean draft advances the reader to generation 2. In its second phase it creates a separate local database, reconstructs the valid and omitted builds' synthetic tables and changes one assumption at a time. It compares the original policy against `pg-policy`, checks that removing a required test changes both digests, verifies the effect of approved SQL pins, and checks rejection, hold and validation-error paths. The script expects some commands to exit nonzero. Its own final success line appears only after all assertions pass. It cleans up the fixture databases and temporary outputs on exit.

The initial code had SHA-256 prefixes `690a6bcf0388` for `src/dbt.rs` and `45480b33f2eb` for `src/pg.rs`. The collector rerun used `0cf1fed23dac` and `fc5dd9fd6332`. The integrated publication check also includes the attempt binding in `src/pg.rs` at `2ed22807f2b8`. These identify the reviewed source snapshots. Future contract versions may change the exact digest strings. The script tests the relationships between results.

## What remains outside the test

- A relation name cannot establish independent ownership or provenance. A view definition can change at the same name. Keep control sources and their definitions under separate authority and monitor changes.
- The collector validates an exact bounded key/value projection and one scheduled tick. A wider customer model needs an explicit decision about every additional published field.
- Run-specific evidence can change while the approved agreement remains constant. A trusted coordinator must capture the invocation independently, seal the actual draft, and provide current completion evidence. Distinct audit IDs do not authenticate an artifact producer.
- The [PostgreSQL publication guard](../integrations/postgres/README.md) uses a small, synthetic payload in a throwaway database. No external approval system, production workload or real customer notifications were exercised. The observed cases do not estimate incident prevalence.
