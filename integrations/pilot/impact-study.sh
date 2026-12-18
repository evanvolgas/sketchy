#!/usr/bin/env bash
# Dry-run replay of independent and repeated reader-impact signals.
set -euo pipefail
umask 077
[[ $# == 1 && -f $1 ]] || { echo 'usage: impact-study.sh QUALIFICATION.jsonl' >&2; exit 2; }
root=$(cd "$(dirname "$0")/../.." && pwd)
study="${SKETCHY_STUDY:-$root/target/release/examples/attention_study}"
bin="${SKETCHY_BIN:-$root/target/release/sketchy}"
results="$root/research/results/product"
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
trap 'exit 130' INT TERM
"$study" < "$1" | cmp - "$results/attention-study.json"
# Compare both release ages with one and two healthy confirmations.
for name in verified_harm adjacent_harm repeated_impact distinct_impact continuous; do
  source_case=$name
  modes='none stable'
  case "$name" in
    repeated_impact|distinct_impact) source_case=repeated_impact; modes='none stable fresh' ;;
    continuous) source_case=unchanged; modes='none stable fresh late' ;;
  esac
  "$study" --request "$source_case" < "$1" |
    jq --arg name "$name" '
      if $name=="distinct_impact" then
        .labels |= [.[] | if (.first-1)%48==12 then
          .first as $a | {first:$a,last:($a+1),needed:"page"},
            {first:($a+2),last:($a+2),needed:"clean"},
            {first:($a+3),last:($a+4),needed:"page"}
          else . end] | .budgets.max_pages+=5
      elif $name=="continuous" then
        (.observations[]|select((.tick-1)%48 | .>=12 and .<=16)|.impact_confirmed)=true
      else . end |
      .candidates=[(3,4) as $p | (1,2) as $r |
        {warn_after_ticks:2,page_after_ticks:$p,recovery_ticks:$r}]' > "$work/base"
  for mode in $modes; do
    jq --arg mode "$mode" '
      .observations |= map(if .impact_confirmed then
        if $mode=="stable" then .impact_generation=1
        elif $mode=="fresh" then .impact_generation=.tick
        elif $mode=="late" and (.tick-1)%48!=12 then .impact_generation=1
        else . end else . end)' "$work/base" > "$work/request"
    "$bin" call route_backtest < "$work/request" > "$work/report"
    # Require unchanged scores for each previous control, then compare full
    # traces against CLI journals restarted after tick 15 of the first cycle.
    for i in 0 1 2 3; do
      jq --argjson i "$i" '.candidates[$i] + {owner,dataset,last_good_tick,observations}' \
        "$work/request" > "$work/replay"
      "$bin" call alert_preview < "$work/replay" > "$work/preview"
      for part in 0 1; do
        jq --argjson p "$part" '.observations |= (if $p==0 then .[:15] else .[15:] end)' "$work/replay" |
          "$bin" journal record "$work/trace.db" "$name-$mode-$i" > "$work/part-$part"
      done
      jq -scSe --arg name "$name" --arg mode "$mode" --argjson i "$i" \
        --slurpfile report "$work/report" --slurpfile previous "$results/recovery.jsonl" '
        .[0].events as $events | ($report[0].scores[$i] | .recovery_ticks //= 1) as $s |
        select((.[1].events+.[2].events | map(del(.event_id,.audit_id)))==$events and
          ($mode!="none" or $name=="continuous" or any($previous[]; .scenario==$name and .score==$s))) |
        [$events[]|select(.route=="page")] as $pages | select(($pages|length)==$s.pages) |
        {scenario:$name,identity:$mode,page_age:$s.page_after_ticks,recovery:$s.recovery_ticks,
         needed:$report[0].coverage.page_incidents,pages:$s.pages,matched:$s.matched_page,
         missed:$s.missed_pages,extra:$s.unmatched_pages,missed_owner:$s.missed_owner,cost:$s.cost,
         first_cycle:[$pages[] | select(.tick<=264) | (.tick-240)]}' \
         "$work/preview" "$work/part-0" "$work/part-1"
    done
  done
done
# A reset based on a single healthy tick may contradict the two-tick policy.
"$study" --request repeated_impact < "$1" |
  jq '.observations |= map(if .impact_confirmed then .impact_generation=(if (.tick-1)%48==12 then 2 else 1 end) else . end) |
      .candidates=[{warn_after_ticks:2,page_after_ticks:3,recovery_ticks:1}]' > "$work/reset"
"$bin" call route_backtest < "$work/reset" >/dev/null
if jq '.candidates += [(.candidates[0] | .recovery_ticks=2)]' "$work/reset" |
    "$bin" call route_backtest > "$work/out" 2>"$work/err"; then
  echo 'accepted a backward generation in an open episode' >&2
  exit 1
fi
[[ ! -s $work/out ]]
grep -q 'impact generation went backwards' "$work/err"
