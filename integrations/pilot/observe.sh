#!/usr/bin/env bash
# Each attempt is a possible final outcome for the SAME tick. Only record the
# actual final one. Use a separate hypothetical history for the blocked case.
set -euo pipefail
umask 077
out=$1
bin=${SKETCHY_BIN:?}
approvals=$(dirname "$0")/approved.json
for scenario in failed omitted empty changed masked valid; do
  dir="$out/$scenario"
  approved=$(jq -er --arg name "$scenario" '.[$name]' "$approvals")
  jq -n --arg approved "$approved" --slurpfile receipt "$dir/receipt.json" --slurpfile visible "$dir/visible.json" '
    if ($receipt|length)!=1 or ($visible|length)>1 then error("ambiguous release evidence") else
    {dataset:"orders",scope:"demo",tick:42,receipt:$receipt[0],visible:$visible[0],
     approved_policy_digest:$approved,incident:false,impact_confirmed:false} end' > "$dir/observe.json"
  "$bin" call release_observation < "$dir/observe.json" > "$dir/observation.json"
  jq -e --arg name "$scenario" '.published==($name=="valid") and .tick==42' "$dir/observation.json" > /dev/null
done
# Only the corrected release was visible at the scheduled close. The health
# inputs above are synthetic. The publication facts come from PostgreSQL.
jq -n --slurpfile obs "$out/valid/observation.json" '
    {dataset:"orders",scope:"demo",owner:"demo-team",last_good_tick:41,warn_after_ticks:2,
     page_after_ticks:3,observations:$obs}' > "$out/close.json"
"$bin" journal record "$out/orders.db" orders.demo < "$out/close.json" > "$out/close-result.json"
jq -e '.written==1 and .events==[] and .state.last_good_tick==42' "$out/close-result.json" > /dev/null
jq --slurpfile obs "$out/changed/observation.json" '.observations=$obs' "$out/close.json" |
  "$bin" call alert_preview > "$out/if-still-blocked.json"
jq -e '.events | length==1 and .[0].route=="owner"' "$out/if-still-blocked.json" > /dev/null
echo "Recorded one verified close. If still blocked at close, the swap would have proposed one owner notice."
