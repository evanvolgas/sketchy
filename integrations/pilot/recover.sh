#!/usr/bin/env bash
# Follow or replay qualification output and restart the process at each delivery.
set -euo pipefail
umask 077
if [[ $# != 3 ]]; then
    echo "usage: recover.sh INPUT.jsonl NEW.db TICKS" >&2
    exit 2
fi
bin=${SKETCHY_BIN:?}
input=$1
db=$2
[[ ! -e $db ]]
for ((tick=1; tick<=$3; tick++)); do
    for ((attempt=1; attempt<=60; attempt++)); do
        if [[ $(wc -l < "$input") -ge $tick ]]; then break; fi
        sleep 2
    done
    line=$(sed -n "${tick}p" "$input")
    [[ -n $line ]]
    args=$(jq -ce --argjson tick "$tick" 'select(.tick==$tick) |
      {dataset:"orders",owner:"demo",last_good_tick:0,warn_after_ticks:2,page_after_ticks:4,
       observations:[{tick,verdict,published:(.verdict=="pass"),incident:false,impact_confirmed:false,reason:.case}]}' <<<"$line")
    result=$("$bin" journal record "$db" qualification <<<"$args")
    jq -e --argjson original "$line" '.written==1 and .duplicates==0 and
         .state.tick==$original.tick and (.state.tick-.state.last_good_tick)==$original.stale and
         .events[0].route==$original.action' <<< "$result" >/dev/null
    "$bin" journal record "$db" qualification <<<"$args" |
         jq -e '.written==0 and .duplicates==1 and .events==[]' >/dev/null
    if (( tick%12==0 )); then
        changed=$(jq -c '.observations[0].reason="disputed"' <<<"$args")
        if "$bin" journal record "$db" qualification <<<"$changed" >/dev/null 2>&1; then
            echo 'conflict accepted' >&2
            exit 1
        fi
    fi
    jq -c '{tick:.state.tick,route:.events[0].route,id:.events[0].event_id,retry_suppressed:true,conflict_tested:(.state.tick%12==0)}' <<<"$result"
done
