#!/usr/bin/env bash
# Assert the expected CLI behavior on every scenario from demo.sh.
# This test harness returns success when the failure cases were blocked.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo "usage: bash integrations/dbt/check.sh SKETCHY_BINARY DEMO_OUTPUT_DIR" >&2
  exit 2
fi
bin=$1
out=$2
[[ -x "$bin" ]] || exit 1
scenarios=(valid failed omitted)
if [[ -d "$out/empty" || -d "$out/masked" ]]; then scenarios+=(empty masked); fi
if [[ -d "$out/changed" ]]; then scenarios+=(changed); fi
for scenario in "${scenarios[@]}"; do
  case "$scenario" in
    valid|changed) expected=pass; dbt_code=0 ;;
    failed) expected=reject; dbt_code=1 ;;
    omitted|empty|masked) expected=hold; dbt_code=0 ;;
  esac
  dir="$out/$scenario"
  [[ $(cat "$dir/exit_code") == "$dbt_code" ]] || exit 1
  # A regression could hold for an unrelated reason. First verify what dbt
  # actually executed, including the two superficially successful dry runs.
  jq -en --arg scenario "$scenario" --slurpfile policy "$dir/policy.json" \
      --slurpfile manifest "$dir/manifest.json" --slurpfile results "$dir/run_results.json" '
    $policy[0] as $p | $manifest[0] as $m | $results[0] as $r |
    ($r.results | INDEX(.unique_id)) as $by_id |
    "test.sketchy_demo.ledger_matches" as $ledger |
    $m.metadata.invocation_id == $p.invocation_id and
    $r.metadata.invocation_id == $p.invocation_id and
    $m.nodes[$ledger].resource_type == "test" and
    $m.nodes[$p.model].schema == $p.schema and
    $r.args.empty == ($scenario == "empty") and
    $by_id[$p.model].status == "success" and
    $by_id["test.sketchy_demo.unique_order_keys"].status == "pass" and
    $m.nodes[$ledger].config.fail_calc ==
      (if $scenario == "masked" then "count(*) filter (where order_id > 10)" else "count(*)" end) and
    (if $scenario == "omitted" then ($by_id | has($ledger) | not)
     elif $scenario == "failed" then $by_id[$ledger].status == "fail" and $by_id[$ledger].failures == 2
     else $by_id[$ledger].status == "pass" and $by_id[$ledger].failures == 0 end)
  ' >/dev/null
  code=0
  report=$("$bin" dbt-check "$dir/policy.json" "$dir" "$dbt_code") || code=$?
  jq -ce --arg scenario "$scenario" --argjson dbt_code "$dbt_code" \
    '{scenario:$scenario,dbt_exit:$dbt_code,verdict,checks,holds,violations}' <<< "$report"
  jq -e --arg expected "$expected" '.verdict == $expected' <<< "$report" >/dev/null
  if [[ $expected == pass ]]; then
    [[ $code == 0 ]] || exit 1
  else
    [[ $code != 0 ]] || exit 1
  fi
done
