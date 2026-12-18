#!/usr/bin/env bash
# Follow a cycle trial. Stop after the requested number of committed log
# records. Fail visibly if the publisher stops advancing for two minutes.
set -euo pipefail
[[ $# == 2 && ( $2 == 18 || $2 == 180 ) ]] || { echo 'expected cycle output directory and count (18 or 180)' >&2; exit 2; }
root=$(cd "$(dirname "$0")/../.." && pwd)
out=$1
count=$2
[[ -x "$out/sketchy" && -s "$out/log.jsonl" && -s "$out/journal.db" ]]
for ((n=1;n<=count;n++)); do
    attempts=0
    while (( $(wc -l < "$out/log.jsonl") < n )); do
        attempts=$((attempts+1))
        if ((attempts>60)); then echo "Missing close $n" >&2; exit 1; fi
        sleep 2
    done
    sed -n "${n}p" "$out/log.jsonl"
done | "$root/target/release/examples/follow" "$out/sketchy" "$out/journal.db" "$count"
