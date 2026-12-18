#!/usr/bin/env bash
# Local rehearsal only. The catalog, auditor and publisher share one machine.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
sk=${SKETCHY_BIN:-./target/release/sketchy}
work=$(mktemp -d "${TMPDIR:-/tmp}/sketchy.XXXXXXXX")
trap 'rm -rf "$work"' EXIT

# The fixture has 1,000 orders and 1,000 payments. Four payments refer to
# three absent orders. Each run rebuilds both tables in a private database.
for revision in 41 42; do
  update=''
  if [[ $revision == 41 ]]; then
    update='UPDATE payments SET order_id=1001 WHERE order_id IN (997,998);
            UPDATE payments SET order_id=order_id+3 WHERE order_id IN (999,1000);'
  fi

  # Stand in for the catalog. Only the payments revision changes.
  jq --arg r "$revision" '
    .candidate_commit="catalog-"+$r | .policy_generation=11 |
    .limits={orphan_keys:0,null_child_rows:0} | .checks={} |
    (.manifest.payments,.outputs.payments.revision) |=
      (.candidate_revision="pay-"+$r | .candidate_digest="demo-payment-manifest-"+$r)
  ' examples/wap/release.json > "$work/catalog"
  jq --arg r "$revision" '.binding.candidate_commit="catalog-"+$r' \
    examples/wap/references.json > "$work/query"
  "$sk" call sql_references < "$work/query" > "$work/plan"
  id=$(jq -er .plan_id "$work/plan")
  sql=$(jq -er .sql "$work/plan")
  row=$(sqlite3 -batch -bail -init /dev/null -separator , :memory: "
    CREATE TABLE orders(day_id INTEGER, id INTEGER);
    WITH RECURSIVE ids(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM ids WHERE i<1000)
    INSERT INTO orders SELECT 42,i FROM ids;
    CREATE TABLE payments AS SELECT day_id, id AS order_id FROM orders;
    UPDATE payments SET order_id=1 WHERE order_id=2;
    $update
    $sql")

  # Auditor. A withheld result and a confirmed violation both stop the job.
  for complete in false true; do
    jq --slurpfile query "$work/query" --arg id "$id" --argjson row "[$row]" \
      --argjson complete "$complete" \
      '.foreign_key=($query[0]+{plan_id:$id,row:$row,complete:$complete})' \
      "$work/catalog" > "$work/request"
    code=0
    "$sk" gate release < "$work/request" > "$work/receipt" 2>"$work/log" || code=$?
    expected=hold
    if [[ $complete == true ]]; then
      if [[ $revision == 41 ]]; then expected=reject; else expected=pass; fi
    fi
    jq -ser --arg want "$expected" --argjson code "$code" '
      select(length==1) | .[0] |
      select(.verdict==$want and ((.verdict=="pass")==($code==0))) |
      .foreign_key as $q |
      [.candidate_commit,.verdict,(
        if $q.status=="incomplete" then "waiting for a complete count"
        elif $q.status=="mismatch" then
          "\($q.counts.orphan_keys) missing order IDs affect \($q.counts.orphan_rows) payments"
        elif $q.status=="matched" then "requirements met"
        else error("unexpected query result") end)] | @tsv
    ' "$work/receipt" || { cat "$work/log" >&2; exit 1; }
  done
done

# Publisher. In a real job protect the auditor receipt, and independently
# read the approved manifest, query plan and policy generation at commit.
pin=$(jq -er .receipt_digest "$work/receipt")
for generation in 11 12; do
  jq --arg id "$id" --arg pin "$pin" --argjson g "$generation" '
    {base_commit,candidate_commit,manifest,limits,policy_generation:$g,
     foreign_key_plan_id:$id,receipt_digest:$pin}' "$work/catalog" > "$work/current"
  code=0
  "$sk" gate verify "$work/current" < "$work/request" > "$work/result" 2>"$work/log" || code=$?
  jq -ser --argjson g "$generation" --argjson code "$code" '
    select(length==1) | .[0] |
    select(.audit_verdict=="pass" and .eligible==($g==11) and .eligible==($code==0)
           and .verdict==(if $g==11 then "pass" else "hold" end)) |
    ["policy \($g)",.verdict,(.holds[0] // "eligible for an atomic check")] | @tsv
  ' "$work/result" || { cat "$work/log" >&2; exit 1; }
done
