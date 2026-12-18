#!/usr/bin/env bash
# Compare two pg-audit release binaries in one disposable PostgreSQL container.
set -euo pipefail
set +x
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
if [[ $# != 3 ]]; then
    echo "usage: bash integrations/pilot/paired.sh OLD_BIN NEW_BIN NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
for tool in docker jq openssl rustc; do command -v "$tool" >/dev/null; done
mkdir -- "$3"
out=$(cd "$3" && pwd)
tmp=$(mktemp -d)
cid=''
cleanup() {
    if [[ -n $cid ]]; then docker rm -f "$cid" >/dev/null || true; fi
    rm -rf "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cp "$1" "$tmp/old"
cp "$2" "$tmp/new"
for bin in old new; do
    "$tmp/$bin" --help | grep 'pg-audit' >/dev/null
    "$tmp/$bin" --help | grep 'pg-policy' >/dev/null
done
if cmp -s "$tmp/old" "$tmp/new"; then echo 'Please supply distinct builds.' >&2; exit 2; fi

# Read counters outside each CLI interval, then reset for the next invocation.
# The disposable database has only one client using this role at a time.
rustc --edition 2024 -o "$tmp/timer" - <<'RS'
use std::{env, fs, process::Command, time::Instant};
const METRICS: &str = "
SELECT json_build_object(
    'sql_ms',sum(total_exec_time+total_plan_time),
    'history_ms',sum(total_exec_time) FILTER (WHERE query ILIKE '%history%'),
    'history_calls',sum(calls) FILTER (WHERE query ILIKE '%history%'),
    'ledger_ms',sum(total_exec_time) FILTER (WHERE query ILIKE '%jsonb_agg%'),
    'ledger_calls',sum(calls) FILTER (WHERE query ILIKE '%jsonb_agg%'),
    'reads',sum(shared_blks_read),'temp_writes',sum(temp_blks_written))
FROM pg_stat_statements WHERE userid='collector'::regrole";
fn main() {
    let a = env::args().collect::<Vec<_>>();
    let expected = fs::read("control").unwrap();
    let code = a[2].parse::<i32>().unwrap();
    for trial in 1..=20 {
        let order = if trial % 2 == 1 { ["old", "new"] } else { ["new", "old"] };
        for bin in order {
            let mut cmd = Command::new(format!("./{bin}"));
            cmd.args(["pg-audit", "job"]);
            let start = Instant::now();
            let r = cmd.output().unwrap();
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(r.status.code(), Some(code), "{}", String::from_utf8_lossy(&r.stderr));
            assert!(r.stdout == expected, "receipt changed for {bin}, pair {trial}");
            let p = Command::new("docker").env_remove("SKETCHY_PG_DSN")
                .args(["exec", &a[1], "psql", "-U", "postgres", "-XqAt", "-v", "ON_ERROR_STOP=1",
                    "-c", METRICS, "-c", "SELECT pg_stat_statements_reset()"])
                .output().unwrap();
            assert!(p.status.success(), "{}", String::from_utf8_lossy(&p.stderr));
            let stats = std::str::from_utf8(&p.stdout).unwrap().lines().next().unwrap();
            println!(r#"{{"pair":{trial},"build":"{bin}","ms":{ms:.4},"server":{stats}}}"#);
        }
    }
}
RS
image=postgres@sha256:97fb53376be3e4fb1a8a61421daa69dcc3bf2fa39bda3259f5245f9a455af1a9
POSTGRES_PASSWORD=$(openssl rand -hex 24)
export POSTGRES_PASSWORD
cid=$(docker run --rm -d --memory=1g --cpus=2 -p 127.0.0.1::5432 -e POSTGRES_PASSWORD \
    "$image" -c shared_preload_libraries=pg_stat_statements \
    -c pg_stat_statements.track_planning=on -c shared_buffers=256MB \
    -c work_mem=4MB -c max_parallel_workers_per_gather=0 -c jit=off)
unset POSTGRES_PASSWORD
for _ in {1..120}; do
    if docker exec "$cid" pg_isready -h 127.0.0.1 -U postgres >/dev/null; then break; fi
    sleep 0.25
done
address=$(docker port "$cid" 5432/tcp)
[[ "$address" =~ ^127\.0\.0\.1:[0-9]+$ ]]
pg(){ docker exec -i "$cid" psql -U postgres -XqAt -v ON_ERROR_STOP=1 "$@"; }
secret=$(openssl rand -hex 24)
BENCH_SECRET=$secret docker exec -i -e BENCH_SECRET "$cid" psql -U postgres -XqAt -v ON_ERROR_STOP=1 <<'SQL'
\getenv secret BENCH_SECRET
CREATE EXTENSION pg_stat_statements;
CREATE ROLE collector LOGIN PASSWORD :'secret';
ALTER ROLE collector SET default_transaction_read_only=on;
REVOKE TEMP ON DATABASE postgres FROM PUBLIC;
CREATE SCHEMA demo;
GRANT USAGE ON SCHEMA demo TO collector;
SQL
dsn="host=127.0.0.1 port=${address##*:} dbname=postgres user=collector password=$secret sslmode=disable"
{
    date -u
    echo "$image"
    for bin in old new; do
        echo "$bin"
        "$tmp/$bin" --version
        openssl dgst -sha256 < "$tmp/$bin"
    done
    pg -c "SELECT version(); SHOW shared_buffers; SHOW work_mem; SHOW block_size"
} > "$out/paired-env.txt"

# All timed cases use matching ledger keys and amounts, including NULLs.
create_data() {
    local n=$1 ref=$2 draft=$3
    pg -v n="$n" -v ref="$ref" -v draft="$draft" <<'SQL'
SET client_min_messages=warning;
DROP TABLE IF EXISTS demo.draft, demo.ledger, demo.history;
CREATE TABLE demo.draft AS SELECT 42::int AS window_id, i AS order_id,
    :draft AS price_cents FROM generate_series(1,:n) i;
CREATE TABLE demo.ledger AS SELECT 42::int AS window_id, i AS order_id,
    :draft AS price_cents FROM generate_series(1,:n) i;
CREATE TABLE demo.history AS SELECT t AS window_id, i AS order_id,
    :ref AS price_cents FROM generate_series(26,41) t
    CROSS JOIN generate_series(1,:n) i ORDER BY t,i;
CREATE INDEX ON demo.history(window_id);
GRANT SELECT ON ALL TABLES IN SCHEMA demo TO collector;
VACUUM ANALYZE demo.draft;
VACUUM ANALYZE demo.ledger;
VACUUM ANALYZE demo.history;
SQL
}
make_job() {
    jq --argjson n "$1" --argjson h "$2" '
        .database="postgres" | .role="collector" | .candidate="demo.draft" |
        .history="demo.history" | .ledger="demo.ledger" | .expected_rows=$n |
        .training=[range(42-$h;42)|{tick:.,expected_rows:$n}] |
        .contract.fields[0].policy.train=$h | del(.contract.limits.dbt_build)' \
        "$root/integrations/pilot/orders.json" > "$tmp/job"
}
# Compare status and complete receipt bytes, including audit identity and evidence.
check_receipt() {
    local bin=$1 expected=$2 rc=0
    SKETCHY_PG_DSN="$dsn" "$tmp/$bin" pg-audit "$tmp/job" > "$tmp/got" 2>"$tmp/err" || rc=$?
    if [[ $rc != "$expected" || ! -s "$tmp/got" ]]; then cat "$tmp/err" >&2; exit 1; fi
    if [[ ! -e $tmp/control ]]; then cp "$tmp/got" "$tmp/control"; fi
    cmp "$tmp/control" "$tmp/got"
}
time_case() {
    local scenario=$1 n=$2 h=$3 verdict=$4 rc=0 bin
    echo "Timing $scenario, $n rows, $h windows" >&2
    make_job "$n" "$h"
    if [[ $verdict != pass ]]; then rc=1; fi
    rm -f "$tmp/control"
    for bin in old new new old; do check_receipt "$bin" "$rc"; done
    jq -e --argjson n "$n" --argjson h "$h" --arg scenario "$scenario" --arg verdict "$verdict" '
        .fields["orders.price_cents.v1"].seasonal.evidence as $e |
        .verdict==$verdict and .collection.read_only and .collection.role=="collector"
        and .collection.ledger_rows==$n and .collection.checks.unit_mismatches==0
        and .collection.checks.duplicate_keys==0 and $e.reference_windows==$h
        and (($e.current.bins|add)+$e.current.nulls==$n)
        and (($e.reference.bins|add)+$e.reference.nulls==$h*$n)
        and (if $scenario=="shift" then
                 $e.shape==1 and $e.reference.bins[4]==$h*$n and $e.current.bins[5]==$n
                 and (.warnings|length)==1
             elif $scenario=="ties" then
                 $e.shape==0 and $e.current.bins[0]==0 and all($e.current.bins[1:][]; .==$n/10)
             elif $scenario=="nulls" then
                 $e.current.nulls==$n/10 and $e.reference.nulls==$h*$n/20
                 and (.violations[0]|contains("null count"))
             elif $scenario=="skew" then
                 $e.current.bins[-1]==$n/25 and $e.reference.bins[-1]==$h*$n/1000
                 and (.holds[0]|contains("Tail"))
             else $scenario=="uniform" and $e.shape==0 and $e.current.nulls==0 end)' \
        "$tmp/control" >/dev/null
    # Note background demand on shared machines, without capturing usernames.
    if command -v uptime >/dev/null; then
        printf '%s %s %s %s %s\n' "$(date -u +%FT%TZ)" "$scenario" "$n" "$h" \
            "$(LC_ALL=C uptime | awk -F 'load averages?: ' 'NF==2{print $2}')" >> "$out/paired-load.txt"
    fi
    pg -c 'SELECT pg_stat_statements_reset()' >/dev/null
    (cd "$tmp" && SKETCHY_PG_DSN="$dsn" ./timer "$cid" "$rc") > "$tmp/times"
    jq -ces --argjson n "$n" --argjson h "$h" --arg scenario "$scenario" \
        --arg digest "$(openssl dgst -sha256 < "$tmp/control" | awk '{print $NF}')" \
        --slurpfile control "$tmp/control" '
        select(length==40 and all(.[]; .server.ledger_calls==1 and .server.history_calls==
            (if .build=="old" then 2*$h else ($h/16|ceil) end))) |
        {case:$scenario,rows:$n,history:$h,receipt_sha256:$digest,verdict:$control[0].verdict,
            samples:.}' "$tmp/times" >> "$out/paired.jsonl"
}

# Check chunk boundaries and invalid inputs before spending time on benchmarks.
edge() {
    local name=$1 verdict=$2 check=$3 rc=0
    echo "Checking $name" >&2
    if [[ $verdict != pass ]]; then rc=1; fi
    rm -f "$tmp/control"
    check_receipt old "$rc"
    check_receipt new "$rc"
    jq -e --arg verdict "$verdict" ".verdict==\$verdict and ($check)" "$tmp/control" >/dev/null
    jq -c --arg name "$name" --arg digest "$(openssl dgst -sha256 < "$tmp/control" | awk '{print $NF}')" \
        '{case:$name,verdict,receipt_sha256:$digest,holds}' "$tmp/control" >> "$out/paired-edges.jsonl"
}
expect_error() {
    local name=$1 reason=$2 bin rc
    echo "Checking $name" >&2
    for bin in old new; do
        rc=0
        SKETCHY_PG_DSN="$dsn" "$tmp/$bin" pg-audit "$tmp/job" > "$tmp/got" 2>"$tmp/err" || rc=$?
        if [[ $rc != 1 || -s "$tmp/got" ]] || ! grep -Fq "$reason" "$tmp/err"; then
            cat "$tmp/err" >&2; exit 1;
        fi
    done
    jq -cn --arg name "$name" --arg reason "$reason" \
        '{case:$name,verdict:"no receipt",reason:$reason}' >> "$out/paired-edges.jsonl"
}
edit_job() { jq "$1" "$tmp/job" > "$tmp/edited" && mv "$tmp/edited" "$tmp/job"; }
extremes='(ARRAY[-9007199254740992::bigint,-1,0,9007199254740992])[i%4+1]'
create_data 100 "$extremes" "$extremes"
pg <<'SQL'
UPDATE demo.draft SET window_id=512;
UPDATE demo.ledger SET window_id=512;
TRUNCATE demo.history;
INSERT INTO demo.history SELECT t,order_id,price_cents FROM generate_series(256,511) t CROSS JOIN demo.draft;
CREATE TABLE demo.previous AS SELECT window_id,order_id,7500::bigint AS price_cents FROM demo.draft;
GRANT SELECT ON demo.previous TO collector;
VACUUM ANALYZE demo.history;
SQL
make_job 100 2
edit_job '.tick=512 | .training=[range(256;512)|{tick:.,expected_rows:100}]
    | .contract.fields[0].policy.train=256'
edge max_history pass '.fields[].seasonal.evidence | .reference_windows==256 and .shape==0'
edit_job '.training=.training[-17:] | .contract.fields[0].policy.train=17 |
    .contract.fields[0].policy.layout.cuts=[-9007199254740992,range(-8;9)+0.5,9007199254740992]'
edge wide_17 pass '.fields[].seasonal.evidence | .reference_windows==17 and .shape==0 and .current.bins[-1]==25'
pg -c 'UPDATE demo.history SET price_cents=9007199254740993 WHERE window_id=511 AND order_id=1'
expect_error beyond_max 'outside exact profile range'
pg -c 'UPDATE demo.history SET price_cents=-9007199254740993 WHERE window_id=511 AND order_id=1'
expect_error below_min 'outside exact profile range'
pg -c 'DELETE FROM demo.history WHERE window_id=511'
expect_error missing_tick 'manifest'
edit_job '.training[-1].expected_rows=0'
edge expected_empty hold '.holds[0] | contains("insufficient evidence")'
pg <<'SQL'
TRUNCATE demo.history;
INSERT INTO demo.history SELECT t,i,
    CASE WHEN t=496 THEN 9007199254740993::bigint WHEN i=1 THEN NULL ELSE t%4 END
    FROM generate_series(494,511) t CROSS JOIN LATERAL generate_series(1,100+t%3) i;
SQL
edit_job '.training=[range(494;512)|select(.!=496)|{tick:.,expected_rows:(100+.%3)}]
    | .contract.mode="replace" | .contract.fields[0].max_replacement_shape=0.05
    | .published="demo.previous" | .published_rows=100'
edge sparse_replace hold '(.fields[].seasonal.evidence.reference.nulls==17)
    and any(.holds[];contains("replacement shape exceeded"))'
edit_job '.published_rows=99'
expect_error published_mismatch 'manifest'
edit_job '.published_rows=100 | .training[-1].expected_rows+=1'
expect_error history_mismatch 'manifest'

uniform='((i-1)%100+1)*100'
for rows in 1000 10000 100000; do
    create_data "$rows" "$uniform" "$uniform"
    for windows in 2 8 16; do time_case uniform "$rows" "$windows" pass; done
done
create_data 10000 2499 2500
time_case shift 10000 8 pass
ties='(ARRAY[100,200,500,1000,2500,5000,7500,9000,9500,10001])[i%10+1]'
create_data 10000 "$ties" "$ties"
time_case ties 10000 8 pass
create_data 10000 'CASE WHEN i%20<>0 THEN 500 END' 'CASE WHEN i%10<>0 THEN 500 END'
time_case nulls 10000 8 reject
create_data 10000 'CASE WHEN i%1000=0 THEN 10001 ELSE 100 END' 'CASE WHEN i%25=0 THEN 10001 ELSE 100 END'
time_case skew 10000 8 hold

jq -sr '
    def mean: add/length;
    def median: sort | (.[9]+.[10])/2;
    def dec: if type=="number" then . * 100 | round / 100 else . end;
    def stats:
      [.[].ms] as $w | [($w|min),($w|median),($w|sort|.[18]),($w|max),($w|mean),
      ([.[].server.sql_ms]|mean),([.[].server.history_ms]|mean),
      ([.[].server.ledger_ms]|mean),([.[].server.history_calls]|mean),
      ([.[].server.reads]|mean),([.[].server.temp_writes]|mean*8)];
    ["min_ms","median_ms","p95_ms","max_ms","mean_ms","sql_ms","history_ms",
     "ledger_ms","history_calls","reads","temp_write_kib"] as $keys |
    (["case","rows","history","verdict","new_faster_pairs","median_saved_ms","median_saved_pct"]
      + ($keys|map("old_"+.)) + ($keys|map("new_"+.)) | @csv),
    (.[] | [.samples[]|select(.build=="old")] as $old |
      [.samples[]|select(.build=="new")] as $new |
      [range(20) as $i | $old[$i].ms-$new[$i].ms] as $saved |
      [range(20) as $i | 100*$saved[$i]/$old[$i].ms] as $pct |
      ([.case,.rows,.history,.verdict,([$saved[]|select(.>0)]|length),($saved|median),($pct|median)]
      + ($old|stats) + ($new|stats)) | map(dec) | @csv)' "$out/paired.jsonl" > "$out/paired-summary.csv"
cat "$out/paired-summary.csv"
