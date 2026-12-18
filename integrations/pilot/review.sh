#!/usr/bin/env bash
# Invoked only by the isolated dbt demo with a read-only login.
set -euo pipefail
umask 077
dir=${SKETCHY_DBT_DIR:?}
job="$dir/job.json"
schema=${SKETCHY_DBT_SCHEMA:?}
case ${SKETCHY_DBT_SCENARIO:?} in
  valid) expected=pass ;;
  failed|masked|empty|changed) expected=reject ;;
  omitted) expected=hold ;;
  *) exit 2 ;;
esac
jq --argjson id "${SKETCHY_DBT_ATTEMPT:-null}" --arg s "$schema" '.attempt_id=$id | .candidate_revision=$s | .candidate=($s + ".orders")' "$(dirname "$0")/orders.json" > "$job"
code=0
"$SKETCHY_BIN" pg-audit "$job" "$dir/policy.json" "$dir" "$(cat "$dir/exit_code")" > "$dir/receipt.json" || code=$?
jq -ce '{verdict,dbt:.collection.dbt.verdict,checks:.collection.checks,holds,violations}' "$dir/receipt.json"
jq -e --arg expected "$expected" '.verdict==$expected and .collection.read_only and .collection.ledger_rows==1000' "$dir/receipt.json" >/dev/null
if [[ $expected == pass ]]; then
  [[ $code == 0 ]] || exit 1
else
  [[ $code != 0 ]] || exit 1
fi
if [[ $SKETCHY_DBT_SCENARIO == changed ]]; then
  jq -e '.collection.dbt.verdict=="pass" and .collection.checks.unit_mismatches==2 and
         (.collection.differences | .wrong_values == 2 and .net_change == "0" and .absolute_change == "200") and
         .fields["orders.price_cents.v1"].seasonal.evidence.shape==0' "$dir/receipt.json" >/dev/null
elif [[ $SKETCHY_DBT_SCENARIO == empty ]]; then
  jq -e '.collection.differences.missing_from_draft == 1000' "$dir/receipt.json" >/dev/null
fi
