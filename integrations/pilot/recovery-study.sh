#!/usr/bin/env bash
# Compare two recovery requirements against the same labeled synthetic schedule.
# Reads the 480-row qualification log. Writes aggregate JSONL on stdout only.
set -euo pipefail
umask 077
[[ $# == 1 && -f $1 ]] || { echo 'usage: recovery-study.sh QUALIFICATION.jsonl' >&2; exit 2; }
root=$(cd "$(dirname "$0")/../.." && pwd)
study="${SKETCHY_STUDY:-$root/target/release/examples/attention_study}"
bin="${SKETCHY_BIN:-$root/target/release/sketchy}"
baseline="$root/research/results/product/attention-study.json"
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
trap 'exit 130' INT TERM
# Also require byte-for-byte compatibility of the earlier default-only study.
"$study" < "$1" | cmp - "$baseline"

for case_name in training unchanged three_late four_late blind_monitor strict_controls false_recovery \
  repeated_impact silent_harm verified_harm adjacent_harm distinct_impact spaced_recovery; do
  source_case=$case_name
  case $case_name in
    distinct_impact) source_case=repeated_impact ;;
    spaced_recovery) source_case=false_recovery ;;
  esac
  "$study" --request "$source_case" < "$1" |
    jq --arg scenario "$case_name" '
    # Here each apparent recovery separates two real incidents. The observed
    # stream stays identical to repeated_impact. Only independent labels change.
    if $scenario=="distinct_impact" then
      .labels |= [ .[] | if (.first-1)%48==12 then
        .first as $a | {first:$a,last:($a+1),needed:"page"},
          {first:($a+2),last:($a+2),needed:"clean"},
          {first:($a+3),last:($a+4),needed:"page"}
        else . end ] |
      .budgets.max_pages+=5
    # Insert one additional healthy release after each tick 18 and 20.
    # This leaves two good ticks before the next independent price fault.
    elif $scenario=="spaced_recovery" then
      def shifted: . as $t | ($t-241) as $i |
        $t + 2 * (($i/24)|floor) + (if $i%24>=18 then 1 else 0 end)
        + (if $i%24>=20 then 1 else 0 end);
      .observations |= [.[] | ((.tick-1)%24+1) as $phase | .tick |= shifted |
        ., (select($phase==18 or $phase==20) | .tick+=1)] |
      .labels |= [.[] | ((.first-1)%24+1) as $phase | .first |= shifted | .last |= shifted |
        ., (select($phase==18 or $phase==20) | .first+=1 | .last+=1)]
    else . end |
    .candidates = [ (3,4) as $page | {warn_after_ticks:2,page_after_ticks:$page} |
      ., (. + {recovery_ticks:2}), (. + {recovery_ticks:1}) ]' > "$work/request"

  "$bin" call route_backtest < "$work/request" > "$work/report"
  jq -e --arg name "$case_name" --slurpfile original "$baseline" '
    .coverage.unlabeled_ticks==0 and .scores[0]==.scores[2] and .scores[3]==.scores[5] and
    (if $name=="training" then
       .scores[0]==$original[0].training.scores[2] and .scores[3]==$original[0].training.scores[4]
     elif $original[0].holdout[$name] then .scores[0]==$original[0].holdout[$name].locked
     else true end)' "$work/report" >/dev/null

  for i in 0 1 3 4; do
    jq --argjson i "$i" '.candidates[$i] + {owner,dataset,last_good_tick,observations}' \
      "$work/request" > "$work/preview"
    "$bin" call alert_preview < "$work/preview" > "$work/events"
    # Simulate restarting the process just after phase 15 of the first cycle.
    # In the split outage this is the first recovery observation.
    for part in 0 1; do
      jq --argjson p "$part" '.observations |= (if $p==0 then .[:15] else .[15:] end)' "$work/preview" |
        "$bin" journal record "$work/check.db" "$case_name-$i" > "$work/part-$part"
    done
    jq -scer --arg name "$case_name" --argjson i "$i" --slurpfile report "$work/report" '
      .[0] as $preview | .[1] as $start | .[2] as $end | $report[0].scores[$i] as $s |
      select((($start.events+$end.events) | map(del(.event_id,.audit_id)))==$preview.events and
        $start.duplicates==0 and $end.duplicates==0 and
        $end.state.last_good_tick==$preview.last_good_tick and
        $end.state.active_since==$preview.active_since and $end.state.paged==$preview.paged and
        ($end.state.recovery_progress//0)==($preview.recovery_progress//0) and
        ($preview.events | map(select(.route=="resolve")) | length)==$s.resolutions and
        ($preview.events | map(select(.route=="owner")) | length)==$s.owner_notices and
        ($preview.events | map(select(.route=="page")) | length)==$s.pages) |
      {scenario:$name,coverage:$report[0].coverage,score:($s + {recovery_ticks:($s.recovery_ticks//1)}),
       pending_at_restart:($start.state.recovery_progress//0),
       first_cycle:[$preview.events[] |
         .tick=(.tick-$start.state.tick+15) | select(.tick <= (if $name=="spaced_recovery" then 26 else 24 end)) |
         {tick,route}]}' "$work/events" "$work/part-0" "$work/part-1"
  done
done
