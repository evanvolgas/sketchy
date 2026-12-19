# Review a release before publication

Orders pass their checks. Payments pass too. Three order IDs in the payments file have no matching order. The release must stay private.

New to this workflow? [Follow the rows, the price warning and the alert timeline](how-it-works.md). To run a check, pick the question you need answered.

| Question | Command | What to use |
|---|---|---|
| What went wrong? | `brief` | Short list of reasons and a suggested next step |
| Should the job stop? | `gate release` | Exit status and a full receipt for this version |
| Is the old pass still usable? | `gate verify` | A fresh comparison with the publisher’s current requirements |

A **receipt** is the saved result of a check. It identifies the data and rules evaluated. The **publisher** is the job that can make a new version visible to readers. Only the publisher can enforce the decision.

Run these blocks in one Bash or zsh session from the repository root with Rust and `jq`. They use the [two-table fixture](../examples/wap/release.json). No database server is required. Both SQL examples use the sqlite3 command.

## What blocks this draft?

```sh
set -o pipefail
cargo build --locked --release
sk=./target/release/sketchy
release=examples/wap/release.json
"$sk" brief < "$release" | jq '{verdict, reasons, next_action}'
```

The job supplied both the count of three orphan keys and the limit of zero. Sketchy applies the rule. It cannot establish that the query ran or the limit was approved. Confirm the source records and policy independently. The change in prices is a warning. A shift in prices alone would not block this release.

Use `brief` to inspect the result. Use `gate release` for a CI exit code and retain the full receipt in a protected location. The publisher still has to authenticate the decision, confirm the approved policy and atomically check that the base and candidate revisions are unchanged.

### Let an agent inspect a fixed snapshot

Set `SKETCHY_RELEASE` to the absolute path of the trusted **request** file when starting `sketchy mcp` or `sketchy serve`. The server reads one regular file up to 16 MiB, runs the audit once and retains the brief. Restart for a different draft. The client never supplies a path. Protect local access and treat any text in reasons as untrusted.

For a review-only session, [set `SKETCHY_TOOLS=release_brief`](api.md#give-an-agent-one-job). Call `release_brief` with `{}` and save `receipt_digest`. The first page shows up to five reasons. Counts summarize findings. A single finding may cover many rows.

- To continue, send the original digest and set `offset` to the previous `next_offset`. A positive offset requires the digest. A mismatch means the snapshot changed. Start a fresh review.
- To focus on one table, send the digest and its exact manifest alias in `output`. Aliases in this view allow up to 128 UTF-8 bytes without controls or surrounding whitespace. A passing table can belong to a rejected release. Omit `output` and reset the offset to find the blocker.
- If a name or revision is shortened, consult the protected full receipt with the same digest. The brief never serves raw profiles.

## Rehearse a correction

With Bash, jq and sqlite3, follow two drafts from the auditor to the publisher. The [script](../examples/wap/rehearse.sh) builds local tables in memory and runs a generated key comparison. The price profiles and catalog identities are fixtures. No database credentials are needed.

```sh
bash examples/wap/rehearse.sh
```

| Input | Decision | What changed |
|---|---|---|
| Draft 41, partial count | Hold | Wait for the full count. |
| Draft 41, complete | Reject | Four payments reference three missing order IDs. |
| Draft 42, partial count | Hold | The corrected draft needs its own evidence. |
| Draft 42, complete | Pass | Every payment points to an existing order. |
| Policy 11 | Pass | The publisher can proceed to the atomic check. |
| Policy 12 | Hold | The earlier approval is stale even though the data still passes. |

The script exits zero when all six decisions match expectations. It never publishes. In CI, run the actual `gate release` and `gate verify` commands in separate trusted jobs. Stop on either nonzero exit. The publisher must recheck the current state in the same transaction that makes the draft visible.

## Could someone relax the rule?

Yes, if the same job controls both the data and every requirement. A pass under a three-error allowance looks just like a pass after correcting all three errors. Use `gate verify` in a separate publisher job to compare the audit with the current manifest and approved limits.

This rehearsal simulates two parties with local files. The auditor used a relaxed rule. The publisher still requires zero orphans.

```sh
work=$(mktemp -d "${TMPDIR:-/tmp}/sketchy.XXXXXXXX")
jq '.policy_generation = 10 | .limits.orphan_payment_keys = 3' "$release" > "$work/draft.json"
"$sk" gate release < "$work/draft.json" > "$work/receipt.json"
jq --arg pin "$(jq -er .receipt_digest "$work/receipt.json")" \
  '{policy_generation:10,base_commit,candidate_commit,manifest,limits,receipt_digest:$pin}' \
  "$release" > "$work/publisher.json"

if "$sk" gate verify "$work/publisher.json" < "$work/draft.json" > "$work/result.json"; then
  echo 'Unexpected pass' >&2
  exit 1
fi
jq -e '.audit_verdict == "pass" and .verdict == "hold" and
       .holds[0] == "cross-output contract changed"' "$work/result.json"
```

In production the publisher obtains the current catalog revisions, expected output identities, policy digests and limits independently of the writer. Obtain the original receipt digest from the protected auditor record. A caller controlling both inputs can manufacture agreement. The equivalent `recheck_release` operation accepts `release` and `current` inline for inspection.

Increment `policy_generation` on every policy change, revocation or restoration. For example, restoring generation 10’s rules at generation 12 requires a new audit. Reusing 10 defeats this protection. Unversioned audits remain readable and cannot pass verification. To avoid accepting rounded integers, verification requires counters in `current` through 9,007,199,254,740,991.

Use `eligible` or the verification gate exit code. An unchanged receipt can be a rejection. Never replace a trusted pin with `replayed_receipt_digest` from a mismatch. A separate publisher must check authorization, freshness, revocation and current state atomically with the catalog change. The [single-output PostgreSQL example](../integrations/postgres/README.md) enforces policy generations under lock.

## Did every store deliver?

The draft contains 1,000 rows with the usual prices. The independent closeout lists 400 east, 600 west and zero at a closed store. Try three versions with the same total.

```sh
split='{"east":400,"west":600,"closed":0}'
for observed in "$split" '{"east":400,"west":600}' '{"east":0,"west":1000,"closed":0}'; do
  jq --argjson expected "$split" --argjson actual "$observed" '
    .checks.orphan_payment_keys=0 |
    .manifest.orders.expected_partitions=$expected |
    .outputs.orders += {expected_partitions:$expected, partition_rows:$actual}
  ' "$release" | "$sk" brief | jq '{verdict, reasons}'
done
```

Expect **pass** with a price warning, **hold** for the missing count at the closed store, then **reject** for both incorrect store counts. The example assumes the earlier orphan issue was corrected. Each run is a separate simulation.

* The publisher supplies `expected_partitions` in the manifest and retains it for verification. The audit repeats that split. Use 1–2,048 disjoint names such as stores or calendar dates. Counts must sum to `expected_rows`. Use exact integers up to 9,007,199,254,740,991 and names up to 128 UTF-8 bytes without surrounding whitespace or controls.
* The auditor supplies `partition_rows` from a final count on the sealed candidate. Omit unknown counts. Report zero only with evidence of an empty partition. A missing count holds the release. An unexpected name or a confirmed mismatch rejects it. Existing field checks still apply, including sample size requirements on the full scope.
* These maps work on inline audits, including the single-output `audit`. The PostgreSQL and Snowflake collectors do not populate them. Sketchy cannot verify that a partition scan was complete or that the expected split came from an independent source. Equal counts can hide swapped assignments. [Reconcile by key](#reconcile-by-key) when that matters.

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

This investigation needs the original request. It traces a local unit check on orders. It cannot verify the cross-output orphan count. The unit check passed, yet `shared_inputs` includes `fx`. The price warning applies to orders. Payments share that feed and show no warning. Check a transaction against a separately sourced rate before blaming the feed. The three orphan keys still block publication.

Supply direct parents for each output and reference. Use `[]` for a known source and `null` when its origin is unknown. The graph is a declaration. Even `no_declared_overlap` cannot prove independence. Neither a shared source nor an apparently quiet downstream table establishes cause.

The demo computes a fresh digest for convenience. In production use the original protected `receipt_digest`. It covers all output findings and measurements. The `release_id` alone covers inputs and overall verdict and can stay the same when an engine update changes a warning. The separate `investigation_id` also binds the declared graph and references. None of these fingerprints authenticates the author or establishes publication.

## Where did the orphan count come from?

Use [`sql_references`](../examples/wap/references.json) when several payments can reference one order. This example runs the integer-only PostgreSQL query against a temporary in-memory fixture using the `sqlite3` CLI. Four payments refer to three missing orders. Two valid payments refer to the same existing order.

```sh
refs=examples/wap/references.json
plan=$("$sk" call sql_references < "$refs")
row=$(sqlite3 -batch -bail -init /dev/null -separator , :memory: "
  CREATE TABLE orders(day_id INTEGER, id INTEGER);
  WITH RECURSIVE ids(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM ids WHERE i<1000)
  INSERT INTO orders SELECT 42,i FROM ids;
  CREATE TABLE payments AS SELECT day_id, id AS order_id FROM orders;
  UPDATE payments SET order_id=1 WHERE order_id=2;
  UPDATE payments SET order_id=1001 WHERE order_id IN (997,998);
  UPDATE payments SET order_id=order_id+3 WHERE order_id>=999 AND order_id<=1000;
  $(printf '%s\n' "$plan" | jq -er .sql)")
evidence=$(jq --arg id "$(printf '%s\n' "$plan" | jq -er .plan_id)" --argjson row "[$row]" \
  '. + {plan_id:$id, complete:true, row:$row}' "$refs")
jq --argjson q "$evidence" '
  .policy_generation=11 | .limits={orphan_keys:0, null_child_rows:0} |
  .checks={} | .foreign_key=$q
' "$release" | "$sk" call audit_release |
  jq '{verdict, violations, foreign_key}'
```

Expect `reject`, with three `orphan_keys` and four `orphan_rows`. The release accepts one attached `foreign_key` query. It checks the candidate commit, both output aliases, tick and expected sizes, recomputes the plan ID and derives the two counts. Supplying either count manually alongside the query is an error.

Set `foreign_key_plan_id` in the publisher file to the plan ID generated from the publisher’s independently approved [query inputs](../examples/wap/references.json). Verification requires an exact match, including whether a query is attached. Use fresh, immutable candidate commit IDs. If an executor reuses old counts with a new plan ID, these files alone cannot detect the substitution. Keep an independently authenticated execution record for the sealed inputs.

The rehearsal replaces the fixture’s one cross-output rule with two explicit requirements. Approve both independently in a real release. The counts cover distinct non-null orphan keys and child rows missing any key component. Never reuse prior counts. Incomplete results, a size mismatch on either side, or duplicate or null parent keys leave `checks` empty. Missing required checks hold the release.

Use 1–4 key components. Both relations must expose the complete comparison scope at the same tick. If an order can predate its payment, prepare a parent snapshot containing every eligible order. Comparing only today’s new orders can reject valid payments. A key pointing to the wrong **existing** order can still pass. Verify assignments against a separate source when that matters.

## Reconcile by key

Two orders trade owners. A histogram of customer IDs is identical, yet both orders are wrong. Compare each order against an independently sealed ledger. This rehearsal runs the generated PostgreSQL query on integer data in SQLite.

```sh
draft=examples/wap/audit.json
request=$(jq '{
  binding:{revision, reference_revision:"payments-42"},
  candidate:{dialect:"postgres",relation:"orders",tick_column:"day_id"},
  reference:{dialect:"postgres",relation:"ledger",tick_column:"day_id"},
  keys:[{column:"order_id",kind:"integer"}],
  fields:[{column:"customer_id",kind:"integer"},{column:"cents",kind:"integer"}],
  tick, expected_rows
}' "$draft")
# Run a deliberately narrow check first. Then add the customer ID.
for check in amounts both; do
  spec=$(printf '%s\n' "$request" | jq --arg mode "$check" '
    if $mode=="amounts" then .fields |= map(select(.column=="cents")) else . end')
  plan=$(printf '%s\n' "$spec" | "$sk" call sql_reconcile)
  row=$(sqlite3 -batch -bail -init /dev/null -separator , :memory: "
    CREATE TABLE ledger(day_id INTEGER, order_id INTEGER, customer_id INTEGER, cents INTEGER);
    WITH RECURSIVE ids(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM ids WHERE i<1000)
    INSERT INTO ledger SELECT 42,i,i,100 FROM ids;
    CREATE TABLE orders AS SELECT * FROM ledger;
    UPDATE orders SET customer_id=3-customer_id WHERE order_id IN (1,2);
    $(printf '%s\n' "$plan" | jq -er .sql)")
  jq --argjson spec "$spec" --argjson plan "$plan" --argjson row "[$row]" '
    .contract.limits.reconciliation_errors=0 |
    .reconciliation=($spec + {plan_id:$plan.plan_id, complete:true, row:$row})
  ' "$draft" > "$work/$check.json"
  "$sk" call audit < "$work/$check.json" |
    jq '{verdict, violations, mismatches:.reconciliation.field_mismatches}'
done
```

The amounts-only check passes. Both amounts are correct. The second check rejects the exact same draft because two customers are wrong. This example reuses simulated profiles and revisions. In a real job, run the query in one trusted read-only snapshot and collect all evidence against that same sealed candidate.

Have the publisher independently generate the approved plan from the exact revision, reference revision, keys, fields, relations and scope. Require its `reconciliation_plan_id` in the expected output identity and approve the new policy digest with the zero limit. Verify both at publication. An auditor that omits a field or substitutes a manual zero can still get a passing audit. The publisher’s plan pin catches the substitution. Keep an authenticated record of execution. A job that fabricates the result of the right plan can fool this check.

Attach one decoded query input as `reconciliation` and omit the manual `reconciliation_errors` count. The audit recomputes the plan ID and count. An incomplete result, inconsistent size or invalid ledger keys withhold the check. The required contract holds unless another failure rejects the draft. For a standalone comparison you can omit `binding` and send the ordered result, finality and plan ID back to `sql_reconcile`.

- Use 1–4 key columns and 1–16 compared fields, identically named and typed on both sides. Use exact integers or unpadded text. Text compares as UTF-8 bytes. Two null field values match. Check required presence separately.
- Null keys are counted by row. A repeated key on either side excludes the entire group from value comparisons. The error count combines null draft keys, duplicate draft key groups, missing and extra unique keys, and different matched keys. A paired key with several wrong fields counts once.
- Verify sources, access, window finality, physical types and row counts independently. Check the whole approved set of fields. An unselected column is invisible. A copied faulty reference can agree perfectly. A stale one can reject a real correction. A plan ID binds the request to its generated SQL and cannot verify what a job ran.
- Choose one engine for both plans. Iceberg requires a decimal string `snapshot_id` on each plan. [Backend support](../README.md#connect-a-pipeline-or-agent) varies. Aggregation keeps raw values in the warehouse but can still require two scans and a large grouping operation.

### Recheck one draft

For one output, `gate recheck` reads a publisher file containing `current` and `audit_id`. Here a trusted publisher still requires the two-field plan. Suppose the auditor ran only the amounts check above. Its pass is genuine. The publisher still needs to stop.

```sh
# The publisher uses the approved two-field specification for this rehearsal.
approved=$(printf '%s\n' "$request" | "$sk" call sql_reconcile | jq -er .plan_id)
"$sk" call audit < "$work/both.json" |
  jq --arg id "$approved" '.identity + {reconciliation_plan_id:$id}' > "$work/current.json"
"$sk" gate < "$work/amounts.json" |
  jq --slurpfile expected "$work/current.json" \
  '{audit_id,current:$expected[0]}' > "$work/one.json"
if "$sk" gate recheck "$work/one.json" < "$work/amounts.json" > "$work/verified.json"; then
  echo "Unexpected acceptance" >&2
  exit 1
fi
jq -e 'select(.audit_verdict=="pass" and .verdict=="hold" and .eligible==false)' \
  "$work/verified.json"
```

Expect `audit_verdict: pass` and `eligible: false`. A different plan checked fewer facts. In production the publisher must obtain the current identity and approved plan independently of the draft. Obtain the audit ID from the protected auditor record. The ID covers the single request and verdict. It can stay the same when the engine changes warning details. Use [release verification](#could-someone-relax-the-rule) for a full receipt fingerprint and approval generation. Both workflows require independent authorization and an atomic final check.
