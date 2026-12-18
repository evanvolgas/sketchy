#!/usr/bin/env bash
# Optional end-to-end regression. Only disposable synthetic dbt and PostgreSQL fixtures.
set -euo pipefail
set +x
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
export SKETCHY_BIN=${SKETCHY_BIN:-"$root/target/release/sketchy"}
[[ $SKETCHY_BIN = /* && -x $SKETCHY_BIN ]] || { echo "Set SKETCHY_BIN to the absolute binary path." >&2; exit 2; }
unset SKETCHY_PG_DSN
work=$(mktemp -d)
cid=''
cleanup() {
  if [[ -n $cid ]]; then docker rm --force "$cid" >/dev/null; fi
  rm -r "$work"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$root"

# Generate the artifacts before intentionally reconstructing the same synthetic
# tables in a separate database. The second phase tests consistency, not origin.
bash integrations/pilot/demo.sh "$work/builds"
valid="$work/builds/valid"
omitted="$work/builds/omitted"
jq -e '.verdict=="reject" and .collection.dbt.verdict=="hold" and .collection.checks.unit_mismatches==2' \
  "$work/builds/masked/receipt.json" >/dev/null
jq -e '.verdict=="reject" and .collection.dbt.verdict=="pass" and .collection.checks.unit_mismatches==2' \
  "$work/builds/changed/receipt.json" >/dev/null

POSTGRES_PASSWORD=$(openssl rand -hex 24)
export POSTGRES_PASSWORD
cid=$(docker run --detach --rm -e POSTGRES_PASSWORD -e POSTGRES_DB=sketchy \
  -p 127.0.0.1::5432 postgres@sha256:97fb53376be3e4fb1a8a61421daa69dcc3bf2fa39bda3259f5245f9a455af1a9)
unset POSTGRES_PASSWORD
for _ in {1..60}; do
  if docker exec "$cid" pg_isready -h 127.0.0.1 -U postgres -d sketchy >/dev/null; then break; fi
  sleep 1
done
port=$(docker port "$cid" 5432/tcp)
[[ $port = 127.0.0.1:* ]] || exit 1
secret=$(openssl rand -hex 24)
SKETCHY_DEMO_AUDITOR_PASSWORD=$secret DBT_ENV_SECRET_DEMO_PASSWORD=$(openssl rand -hex 24) \
  docker exec -i -e DBT_ENV_SECRET_DEMO_PASSWORD -e SKETCHY_DEMO_AUDITOR_PASSWORD "$cid" \
    psql -XqAt -v ON_ERROR_STOP=1 -U postgres -d sketchy < integrations/dbt/bootstrap.sql
sql() {
  docker exec "$cid" psql -XqAt -v ON_ERROR_STOP=1 -U postgres -d sketchy -c "$1"
}
sql "CREATE SCHEMA draft_42; CREATE SCHEMA draft_44;
  CREATE TABLE draft_42.orders AS TABLE input.orders_input;
  CREATE TABLE draft_44.orders AS TABLE input.orders_input;
  GRANT USAGE ON SCHEMA draft_42,draft_44 TO auditor;
  GRANT SELECT ON draft_42.orders,draft_44.orders TO auditor"

# Only the audit process receives this connection setting. Nothing is persisted.
audit() {
  local label=$1 expected=$2 dir=$3 policy=$4 job=$5 code=0
  SKETCHY_PG_DSN="host=127.0.0.1 port=${port##*:} dbname=sketchy user=auditor password=$secret sslmode=disable" \
    "$SKETCHY_BIN" pg-audit "$job" "$policy" "$dir" 0 >"$work/$label.json" 2>"$work/$label.err" || code=$?
  if [[ $expected == error ]]; then
    [[ $code != 0 && ! -s "$work/$label.json" ]] || exit 1
    grep -Fq "$6" "$work/$label.err"
    echo "$label blocked by schema validation"
    return
  fi
  if [[ $expected == pass ]]; then
    [[ $code == 0 ]] || exit 1
  else
    [[ $code != 0 ]] || exit 1
  fi
  jq -ce --arg label "$label" --arg expected "$expected" '
    select(.verdict==$expected and .collection.read_only) |
    {case:$label,verdict,policy:.identity.policy_digest[:12],audit:.audit_id[:12],ledger_rows:.collection.ledger_rows}' \
    "$work/$label.json"
}
control() {
  audit "$1" "$2" "$valid" "$valid/policy.json" "$valid/job.json" "${3:-}"
}
approved() {
  "$SKETCHY_BIN" pg-policy "$1/job.json" "$1/policy.json" | jq -er '.policy_digest'
}
differs() {
  local original=$1 other=$2
  jq -e --slurpfile orig "$work/$original.json" '
    .identity.policy_digest!=$orig[0].identity.policy_digest and .audit_id!=$orig[0].audit_id' \
    "$work/$other.json" >/dev/null
}

# Replacing a required-test list can create a different valid contract. A
# publisher checking an independently approved digest must see the difference.
for dir in "$valid" "$omitted"; do
  name=${dir##*/}
  expected=pass
  if [[ $name == omitted ]]; then expected=hold; fi
  audit "$name" "$expected" "$dir" "$dir/policy.json" "$dir/job.json"
  [[ $(approved "$dir") == "$(jq -er .identity.policy_digest "$work/$name.json")" ]] || exit 1
  jq '.tests |= map(select(endswith(".unique_order_keys")))' "$dir/policy.json" > "$work/$name-policy.json"
  audit "$name-short" pass "$dir" "$work/$name-policy.json" "$dir/job.json"
  differs "$name" "$name-short"
done
# Exercise the independent publication decision with exactly the same rows.
# The trusted policy is the fixed digest in approved.json, never the shortened one.
admin() {
  docker exec -i "$cid" psql -XqAt -U postgres -d sketchy -v ON_ERROR_STOP=1 "$@"
}
project="$root/integrations/dbt"
scenario=omitted
schema=draft_44
# shellcheck source=integrations/pilot/guard.sh
source "$root/integrations/pilot/guard.sh"
guard_start
record_attempt() {
  local attempt decision
  attempt=$(guard_stage)
  jq --argjson id "$attempt" '.attempt_id=$id' "$omitted/job.json" > "$work/reserved-job.json"
  audit reserved "$1" "$omitted" "$2" "$work/reserved-job.json"
  jq -e --argjson id "$attempt" '.collection.attempt_id==$id' "$work/reserved.json" >/dev/null
  decision=$(admin -v id="$attempt" -v receipt="$(jq -ce . "$work/reserved.json")" <<'SQL'
SET SESSION AUTHORIZATION sk_auditor;
SELECT sk_guard.decide(:'id'::bigint,:'receipt'::jsonb);
SQL
)
  [[ $decision == "$3" ]] || exit 1
}
record_attempt hold "$omitted/policy.json" recorded
record_attempt pass "$work/omitted-policy.json" identity_mismatch
[[ $(sql "SET ROLE sk_reader; SELECT DISTINCT revision FROM sk_guard.published") == visible_41 ]] || exit 1
echo "Guard refused the weaker test agreement and kept the prior release visible."
jq '.tests |= reverse' "$valid/policy.json" > "$work/reordered.json"
[[ $(approved "$valid") == "$("$SKETCHY_BIN" pg-policy "$valid/job.json" "$work/reordered.json" | jq -er .policy_digest)" ]] || exit 1

# Preserve the row count and change a single historical bin after approval.
# Only this disposable fixture uses the preceding run as a trusted reference.
jq --slurpfile baseline "$work/valid.json" '
  .approved_reference_digest=$baseline[0].collection.reference_digest' \
  "$valid/job.json" > "$work/frozen-job.json"
audit frozen pass "$valid" "$valid/policy.json" "$work/frozen-job.json"
differs valid frozen
jq -e '.collection.reference_matches==true' "$work/frozen.json" >/dev/null
sql "UPDATE input.history SET price_cents=1500 WHERE window_id=40 AND order_id=1"
control refreshed pass
audit history-change hold "$valid" "$valid/policy.json" "$work/frozen-job.json"
jq -e --slurpfile frozen "$work/frozen.json" '
  .identity.policy_digest==$frozen[0].identity.policy_digest and
  .collection.reference_matches==false and any(.holds[];contains("approved reference"))' \
  "$work/history-change.json" >/dev/null
sql "UPDATE input.history SET price_cents=100 WHERE window_id=40 AND order_id=1"

# Keep dbt run evidence separate from the stable policy.
scratch="$work/artifacts"
mkdir "$scratch"
cp "$valid/manifest.json" "$scratch/"
jq '(.results[] | select(.unique_id=="model.sketchy_demo.orders") | .adapter_response.rows_affected)=0' \
  "$valid/run_results.json" > "$scratch/run_results.json"
audit wrong-size hold "$scratch" "$valid/policy.json" "$valid/job.json"
jq -e 'any(.collection.dbt.holds[]; contains("row count"))' "$work/wrong-size.json" >/dev/null

test_id=test.sketchy_demo.unique_order_keys
statement='select * from draft_42.orders where false'
jq --arg id "$test_id" --arg sql "$statement" '.nodes[$id].compiled_code=$sql' \
  "$valid/manifest.json" > "$scratch/manifest.json"
jq --arg id "$test_id" --arg sql "$statement" '(.results[] | select(.unique_id==$id) | .compiled_code)=$sql' \
  "$valid/run_results.json" > "$scratch/run_results.json"
audit unpinned pass "$scratch" "$valid/policy.json" "$valid/job.json"
jq -e --slurpfile baseline "$work/valid.json" '
  .identity.policy_digest==$baseline[0].identity.policy_digest and .audit_id!=$baseline[0].audit_id' \
  "$work/unpinned.json" >/dev/null
# Here the tested baseline is synthetic. Real pins require independent approval.
jq --slurpfile baseline "$work/valid.json" '.compiled_sha256=$baseline[0].collection.dbt.compiled_sha256' \
  "$valid/policy.json" > "$work/pinned.json"
audit pinned-control pass "$valid" "$work/pinned.json" "$valid/job.json"
differs valid pinned-control
audit changed-sql hold "$scratch" "$work/pinned.json" "$valid/job.json"
jq -e 'any(.collection.dbt.holds[]; contains("compiled SQL differs"))' "$work/changed-sql.json" >/dev/null

sql "ALTER TABLE draft_42.orders ADD COLUMN currency text DEFAULT 'USD';
     UPDATE draft_42.orders SET currency=NULL WHERE order_id%10=0"
control extra-column error "exactly key, tick and value columns"
sql "ALTER TABLE draft_42.orders DROP COLUMN currency;
     ALTER TABLE input.price_ledger ADD COLUMN sketchy_version bigint DEFAULT 2;
     CREATE TABLE input.closes(ledger text, tick bigint, version bigint, closed boolean, expected_rows bigint);
     GRANT SELECT ON input.closes TO auditor"
jq '.ledger_guard={manifest:"input.closes",version:2}' "$valid/job.json" > "$work/control-job.json"
guarded() {
  audit "$1" "$2" "$valid" "$valid/policy.json" "$work/control-job.json"
  if [[ -n ${3:-} ]]; then
    jq -e --arg phrase "$3" '
      (.collection.checks.unit_mismatches==null) and
      (.collection.ledger_status.reason | contains($phrase)) and
      any(.holds[];contains($phrase))' "$work/$1.json" >/dev/null
  fi
}
guarded no-close hold 'no close record'
sql "INSERT INTO input.closes VALUES ('input.price_ledger',42,2,false,1000)"
guarded open hold 'not closed'
sql "UPDATE input.closes SET closed=true,version=1"
guarded old hold 'wrong version'
sql "UPDATE input.closes SET version=2,expected_rows=999"
guarded wrong-count hold 'row count'
sql "UPDATE input.closes SET expected_rows=1000; INSERT INTO input.closes TABLE input.closes"
guarded ambiguous hold 'multiple close'
sql "TRUNCATE input.closes; INSERT INTO input.closes VALUES ('input.price_ledger',42,2,true,1000);
     UPDATE input.price_ledger SET sketchy_version=NULL WHERE order_id=111"
guarded missing-stamp hold 'without the required version'
sql "UPDATE input.price_ledger SET sketchy_version=2"
guarded closed pass
differs valid closed
sql "UPDATE draft_42.orders SET price_cents=42 WHERE order_id=91"
guarded closed-wrong-price reject
sql "UPDATE input.price_ledger SET sketchy_version=1"
guarded stale-price hold 'without the required version'
jq -e '.collection.differences.wrong_values == 1' "$work/stale-price.json" >/dev/null
sql "UPDATE draft_42.orders SET order_id=90 WHERE order_id=91"
guarded independent-duplicate reject 'without the required version'
sql "UPDATE draft_42.orders SET order_id=91 WHERE price_cents=42;
     ALTER TABLE input.price_ledger DROP COLUMN sketchy_version"
control wrong-price reject
jq -e '.collection.checks.unit_mismatches==1' "$work/wrong-price.json" >/dev/null
sql "CREATE VIEW input.alias AS SELECT * FROM draft_42.orders; GRANT SELECT ON input.alias TO auditor"
jq '.ledger="input.alias"' "$valid/job.json" > "$work/circular-job.json"
# This is deliberately an invalid control source. Its changed digest is the
# evidence the publishing authority needs to refuse this apparent pass.
audit circular pass "$valid" "$valid/policy.json" "$work/circular-job.json"
differs valid circular
sql "UPDATE draft_42.orders SET price_cents=9100 WHERE order_id=91"
audit circular-clean pass "$valid" "$valid/policy.json" "$work/circular-job.json"
differs valid circular-clean
sql "DELETE FROM input.price_ledger WHERE order_id=999"
control missing-key reject
sql "INSERT INTO input.price_ledger SELECT * FROM input.orders_input WHERE order_id IN (1,999)"
control duplicate-key reject
for case_name in missing-key duplicate-key; do
  jq -e '.collection.checks.unit_mismatches==1' "$work/$case_name.json" >/dev/null
done
jq -e '.collection.ledger_rows==999' "$work/missing-key.json" >/dev/null
jq -e '.collection.ledger_rows==1001' "$work/duplicate-key.json" >/dev/null
jq -e --slurpfile missing "$work/missing-key.json" '.audit_id!=$missing[0].audit_id' \
  "$work/duplicate-key.json" >/dev/null
sql "ALTER TABLE input.price_ledger ALTER COLUMN price_cents TYPE bigint;
     UPDATE input.price_ledger SET price_cents='-9223372036854775808' WHERE order_id=4;
     UPDATE draft_42.orders SET order_id=1001 WHERE order_id=2;
     UPDATE draft_42.orders SET price_cents=NULL WHERE order_id=3;
     UPDATE draft_42.orders SET order_id=NULL WHERE order_id=5;
     UPDATE input.price_ledger SET order_id=NULL WHERE order_id=5"
control mixed reject
jq -e '.collection.checks.unit_mismatches == 7 and
       .collection.differences == {
         null_key_groups:2,missing_from_draft:1,extra_in_draft:1,ambiguous_keys:1,
         null_disagreements:1,wrong_values:1,
         net_change:"9223372036854776208",absolute_change:"9223372036854776208"
       }' "$work/mixed.json" >/dev/null
grep -Fq 'sum of absolute differences 9223372036854776208' "$work/mixed.err"
sql "TRUNCATE input.price_ledger; INSERT INTO input.price_ledger TABLE input.orders_input;
     DROP VIEW input.alias; DROP TABLE draft_42.orders;
     CREATE VIEW draft_42.orders AS SELECT * FROM input.orders_input; GRANT SELECT ON draft_42.orders TO auditor"
control substituted-view error "permanent ordinary table"
echo "Verified policy binding, row counts, statement pins, relation shape and ledger controls."
