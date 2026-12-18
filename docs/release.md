# Review a release before publication

A payment file passes its own checks. Orders pass too. Three of the payments point to missing orders. The release must stay private.

Run these blocks in one shell from the repository root with Rust and `jq`. They use the [two-table fixture](../examples/wap/release.json). No database is required.

## What blocks this draft?

```sh
cargo build --locked --release
sk=./target/release/sketchy
release=examples/wap/release.json
"$sk" brief < "$release" | jq '{verdict, reasons, next_action}'
```

The three orphan keys cause the rejection. The change in prices is a warning. A shift in prices alone would not block this release.

Use `brief` to inspect the result. Use `gate release` for a CI exit code and retain the full receipt in a protected location. The publisher still has to authenticate the decision, confirm the approved policy and atomically check that the base and candidate revisions are unchanged.

### Let an agent inspect a fixed snapshot

Set `SKETCHY_RELEASE` to the absolute path of the trusted **request** file when starting `sketchy mcp` or `sketchy serve`. The server reads one regular file up to 16 MiB, runs the audit once and retains the brief. Restart for a different draft. The client never supplies a path. Protect local access and treat any text in reasons as untrusted.

Call `release_brief` with `{}`. Ask which finding blocks the release, what evidence is missing, and which warnings can wait. The first page includes five reasons at most. Use `output` for one alias or `offset` with the previous `next_offset` to continue. Pin subsequent calls with `receipt_digest`. A passing output never overrides the overall verdict. The counts refer to findings, not affected rows.

## Is the check independent?

Suppose orders and the comparison ledger both use the same currency feed. They can agree down to the cent while both use the wrong exchange rate.

```sh
digest=$("$sk" call audit_release < "$release" | jq -er .receipt_digest)
jq --arg id "$digest" '{
  release: ., receipt_digest: $id,
  parents: {orders:["fx","store"], payments:["fx"],
            ledger:["fx"], fx:[], store:[]},
  references: {orders:{unit_mismatches:"ledger"}}
}' "$release" | "$sk" call investigate_release |
  jq '{release_verdict, comparisons, common_inputs}'
```

The unit check passed, yet `shared_inputs` includes `fx`. The price warning applies to orders. Payments share that feed and show no warning. Check a transaction against a separately sourced rate before blaming the feed. The three orphan keys still block publication.

Supply direct parents for each output and reference. Use `[]` for a known source and `null` when its origin is unknown. The graph is a declaration. Even `no_declared_overlap` cannot prove independence. Neither a shared source nor an apparently quiet downstream table establishes cause.

The demo computes a fresh digest for convenience. In production use the original protected `receipt_digest`. It covers all output findings and measurements. The `release_id` alone covers inputs and overall verdict and can stay the same when an engine update changes a warning. The separate `investigation_id` also binds the declared graph and references. None of these fingerprints authenticates the author or establishes publication.

## Reconcile by key

Two orders trade owners. A histogram of customer IDs is identical, yet both orders are wrong. Ask the source to compare each order against an independently sealed ledger.

```sh
request='{
  "candidate":{"dialect":"postgres","relation":"stage.orders","tick_column":"day_id"},
  "reference":{"dialect":"postgres","relation":"ledger.orders","tick_column":"day_id"},
  "keys":[{"column":"order_id","kind":"integer"}],
  "fields":[{"column":"customer_id","kind":"integer"},{"column":"cents","kind":"integer"}],
  "tick":42,"expected_rows":1000
}'
plan=$(echo "$request" | "$sk" call sql_reconcile)
echo "$plan" | jq '{columns, then_field_mismatches}'
```

Run the generated `.sql` in one trusted read-only snapshot. The next block uses a **simulated** result. The first two counts are the draft and reference sizes. All 1,000 keys pair uniquely. Two have a mismatch, both in `customer_id` and neither in `cents`.

```sh
result=$(echo "$request" |
  jq --arg id "$(echo "$plan" | jq -er .plan_id)" \
    '. + {plan_id:$id, complete:true, row:[1000,1000,0,0,0,0,0,0,0,0,1000,2,2,0]}' |
  "$sk" call sql_reconcile)
echo "$result" | jq '{status, field_mismatches, checks}'
```

Configure a required `reconciliation_errors` limit of zero in the approved contract. The job supplies the returned check alongside existing checks. The example edits a local fixture to illustrate this setup.

```sh
jq --argjson result "$result" '
  .contract.limits.reconciliation_errors = 0 |
  .checks += $result.checks' examples/wap/audit.json |
  "$sk" call audit | jq '{verdict, violations}'
```

Expect a rejection for two errors. With `complete:false`, a wrong reference count, duplicate reference keys or null reference keys, the check is absent. The required contract then holds the draft unless another failure already rejects it. Start each attempt with fresh checks and never reuse an earlier zero.

- Use 1–4 key columns and 1–16 compared fields, identically named and typed on both sides. Use exact integers or unpadded text. Text compares as UTF-8 bytes. Two null field values match. Check required presence separately.
- Null keys are counted by row. A repeated key on either side excludes the entire group from value comparisons. The error count combines null draft keys, duplicate draft key groups, missing and extra unique keys, and different matched keys. A paired key with several wrong fields counts once.
- Verify sources, access, window finality, physical types and row counts independently. Check the whole approved set of fields. An unselected column is invisible. A copied faulty reference can agree perfectly. A stale one can reject a real correction. A plan ID binds the request to its generated SQL and cannot verify what a job ran.
- Choose one engine for both plans. Iceberg requires a decimal string `snapshot_id` on each plan. [Backend support](../README.md#connect-a-pipeline-or-agent) varies. Aggregation keeps raw values in the warehouse but can still require two scans and a large grouping operation.
