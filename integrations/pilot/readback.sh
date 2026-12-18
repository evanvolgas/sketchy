#!/usr/bin/env bash
# Compare paginated HTTP observations with the completed synthetic cycle.
set -euo pipefail
umask 077
[[ $# == 1 ]] || { echo 'expected completed synthetic cycle directory' >&2; exit 2; }
trial=$(cd "$1" && pwd)
root=$(cd "$(dirname "$0")/../.." && pwd)
[[ -s "$trial/journal.db" && -s "$trial/log.jsonl" ]]
work=$(mktemp -d)
SKETCHY_JOURNAL="$trial/journal.db" "$root/target/release/sketchy" serve 0 2> "$work/server.log" &
pid=$!
cleanup() {
  kill -INT "$pid" 2>/dev/null || true
  wait "$pid" || true
  rm -r "$work"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for _ in {1..50}; do
    if grep -q 'http://127.0.0.1:' "$work/server.log"; then break; fi
    sleep 0.1
done
host=$(sed -n 's/^Sketchy API listening on //p' "$work/server.log")
[[ $host =~ ^http://127\.0\.0\.1:[0-9]+$ ]]
get() { curl --silent --show-error --fail --noproxy '*' --max-time 10 "$@"; }
get "$host/health" | jq -e '.status=="ok"' >/dev/null
get "$host/v1/tools" | jq -e 'any(.tools[]; .name=="journal_history")' >/dev/null
cursor=0
pages=0
while :; do
    get "$host/v1/journal_history" -H 'Content-Type: application/json' \
      --data "{\"name\":\"demo\",\"all_ticks\":true,\"limit\":13,\"after_tick\":$cursor}" > "$work/page"
    jq -e --argjson cursor "$cursor" '.dry_run and .after_tick>$cursor and (.items|length)>0' "$work/page" >/dev/null
    jq -cS '.items[]' "$work/page" >> "$work/actual"
    cursor=$(jq -er .after_tick "$work/page")
    pages=$((pages+1))
    if [[ $(jq .more "$work/page") == false ]]; then break; fi
done
jq -cS '{tick,observation,event}' "$trial/log.jsonl" | cmp - "$work/actual"
echo "Verified $pages HTTP pages through tick $cursor."
