#!/usr/bin/env bash
# Measure the actual collector command. Synthetic orders only, in a disposable PG.
set -euo pipefail
set +x
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
if [[ $# != 1 ]]; then echo "usage: bash integrations/pilot/benchmark.sh NEW_OUTPUT_DIRECTORY" >&2; exit 2; fi
mkdir -- "$1"
out=$(cd "$1" && pwd)
tmp=$(mktemp -d)
cid=''
cleanup() {
    if [[ -n $cid ]]; then docker rm -f "$cid" >/dev/null; fi
    rm -rf "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for tool in docker jq openssl rustc; do command -v "$tool" >/dev/null; done
cp "${SKETCHY_BIN:-$root/target/release/sketchy}" "$tmp/sketchy"
bin="$tmp/sketchy"
"$bin" --help | grep 'pg-audit' >/dev/null
"$bin" --help | grep 'pg-policy' >/dev/null
# A monotonic clock around a new process for each run. Compare every receipt
# with the checked, untimed control after the clock stops.
rustc --edition 2024 -o "$tmp/bench" - <<'RS'
use std::{env,fs,process::Command,time::Instant};
fn main(){
    let a=env::args().collect::<Vec<_>>();
    let baseline=fs::read(&a[3]).unwrap();
    for _ in 0..20 {
        let t=Instant::now();
        let r=Command::new(&a[1]).args(["pg-audit",&a[2]]).output().unwrap();
        let ms=t.elapsed().as_secs_f64()*1000.0;
        assert!(r.status.success(),"{}",String::from_utf8_lossy(&r.stderr));
        assert!(r.stdout==baseline,"unexpected receipt change");
        println!("{ms:.4}");
    }
}
RS
image=postgres@sha256:97fb53376be3e4fb1a8a61421daa69dcc3bf2fa39bda3259f5245f9a455af1a9
export POSTGRES_PASSWORD=$(openssl rand -hex 24)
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
    "$bin" --version
    openssl dgst -sha256 < "$bin"
    pg -c "SELECT version(); SHOW shared_buffers; SHOW work_mem; SHOW block_size"
} > "$out/collector-env.txt"
log="$out/collector.jsonl"
for n in 1000 10000 100000; do
    pg -v n="$n" <<'SQL'
SET client_min_messages=warning;
DROP TABLE IF EXISTS demo.draft, demo.ledger, demo.history;
CREATE TABLE demo.draft AS SELECT 42::int AS window_id, i AS order_id,
    ((i-1)%100+1)*100 AS price_cents FROM generate_series(1,:n) i;
CREATE TABLE demo.ledger AS SELECT 42::int AS window_id, i AS order_id,
    ((i-1)%100+1)*100 AS price_cents FROM generate_series(1,:n) i;
CREATE TABLE demo.history AS SELECT t AS window_id, i AS order_id,
    ((i-1)%100+1)*100 AS price_cents FROM generate_series(26,41) t
    CROSS JOIN generate_series(1,:n) i ORDER BY t,i;
CREATE INDEX ON demo.history(window_id);
GRANT SELECT ON ALL TABLES IN SCHEMA demo TO collector;
VACUUM ANALYZE demo.draft;
VACUUM ANALYZE demo.ledger;
VACUUM ANALYZE demo.history;
SQL
    bytes=$(pg -c "SELECT octet_length(jsonb_agg(jsonb_build_object('order_id',order_id,'price_cents',price_cents) ORDER BY order_id,price_cents)::text) FROM demo.draft")
    # Isolate two parts of the reconciliation statement with separate warm
    # control queries. These are probes and cannot be added to the CLI time.
    for variant in digest join; do
        if [[ $variant == digest ]]; then
            probe="SELECT encode(sha256(convert_to(COALESCE(jsonb_agg(jsonb_build_object('order_id',order_id,'price_cents',price_cents) ORDER BY order_id,price_cents),'[]'::jsonb)::text,'UTF8')),'hex') FROM demo.draft"
        else
            probe="WITH d AS (SELECT order_id k,min(price_cents) v,count(*) n FROM demo.draft GROUP BY 1),
                l AS (SELECT order_id k,min(price_cents) v,count(*) n FROM demo.ledger WHERE window_id=42 GROUP BY 1)
                SELECT COALESCE(sum(CASE WHEN d.k IS NULL THEN d.n ELSE d.n-1 END),0)::bigint,
                count(*) FILTER (WHERE d.k IS NULL OR l.k IS NULL OR d.n<>1 OR l.n<>1 OR d.v IS DISTINCT FROM l.v),
                COALESCE(sum(l.n),0)::bigint FROM d FULL JOIN l ON d.k=l.k"
        fi
        for rep in {0..5}; do
            row=$(pg -c "SET ROLE collector; EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) $probe" |
                jq -ce --argjson n "$n" --arg kind "$variant" --argjson rep "$rep" \
                '.[0]|{rows:$n,probe:$kind,trial:$rep,ms:."Execution Time",temp_written:.Plan."Temp Written Blocks",reads:.Plan."Shared Read Blocks"}')
            if ((rep>0)); then echo "$row" >> "$log"; fi
        done
    done
    for h in 2 8 16; do
        echo "Timing $n rows, $h control windows" >&2
        jq --argjson n "$n" --argjson h "$h" '
            .database="postgres" | .role="collector" | .candidate="demo.draft" |
            .history="demo.history" | .ledger="demo.ledger" | .expected_rows=$n |
            .training=[range(42-$h;42)|{tick:.,expected_rows:$n}] |
            .contract.fields[0].policy.train=$h | del(.contract.limits.dbt_build)' \
            "$root/integrations/pilot/orders.json" > "$tmp/job"
        for _ in 1 2; do
            SKETCHY_PG_DSN="$dsn" "$bin" pg-audit "$tmp/job" > "$tmp/control"
        done
        jq -e --argjson n "$n" --argjson h "$h" '
            .verdict=="pass" and .collection.read_only and .collection.role=="collector"
            and .collection.ledger_rows==$n and .collection.checks.unit_mismatches==0
            and .collection.checks.duplicate_keys==0
            and (.fields["orders.price_cents.v1"].seasonal.evidence |
            .reference_windows==$h and .shape==0 and (.current.bins|add)==$n
            and (.reference.bins|add)==($h*$n))' "$tmp/control" >/dev/null
        pg -c 'SELECT pg_stat_statements_reset()' >/dev/null
        SKETCHY_PG_DSN="$dsn" "$tmp/bench" "$bin" "$tmp/job" "$tmp/control" > "$tmp/ms"
        pg > "$tmp/times" <<'SQL'
WITH x AS (SELECT *, CASE
    WHEN query ILIKE '%jsonb_agg%' THEN 'ledger_digest'
    WHEN query ILIKE '%width_bucket%' AND query ILIKE '%history%' THEN 'history_profile'
    WHEN query ILIKE '%sk_total%' AND query ILIKE '%history%' THEN 'history_profile'
    WHEN query ILIKE '%sk_total%' THEN 'draft_profile'
    WHEN query ILIKE '%NOT EXISTS%' THEN 'range'
    WHEN query ILIKE '%IS DISTINCT FROM%' THEN 'scope'
    ELSE 'other' END AS category
    FROM pg_stat_statements WHERE userid='collector'::regrole)
SELECT json_object_agg(category, value) FROM (
    SELECT category, json_build_object('calls',sum(calls),'execution_ms',sum(total_exec_time),
            'planning_ms',sum(total_plan_time),'reads',sum(shared_blks_read),
            'temp_writes',sum(temp_blks_written)) AS value
    FROM x GROUP BY category) as y;
SQL
        jq -cne --argjson n "$n" --argjson h "$h" --argjson bytes "$bytes" --slurpfile wall "$tmp/ms" --slurpfile db "$tmp/times" '
          select(($wall|length)==20 and $db[0].ledger_digest.calls==20
                 and $db[0].draft_profile.calls==20 and $db[0].scope.calls==20
                 and (($db[0].history_profile.calls==20*$h and $db[0].range.calls==20*($h+1))
                    or ($db[0].history_profile.calls==20 and $db[0].range==null)))
          | {rows:$n,history:$h,json_bytes:$bytes,wall_ms:$wall,server:$db[0]}' >> "$log"
    done
done
jq -sr '
   def median: sort | if length%2==0 then (.[length/2-1]+.[length/2])/2 else .[length/2|floor] end;
   def mean20: add / 20;
   def dec: . * 100 | round / 100;
   ["rows","history","min_ms","median_ms","p95_ms","max_ms","mean_ms","server_ms","ledger_digest_ms","history_profile_ms","range_ms","reads","temp_write_kib","digest_probe_ms","join_probe_ms","json_bytes"],
   (. as $all | .[] | select(.history) | .rows as $n | .wall_ms as $w | .server as $s |
   [$n,.history,($w|min),($w|median),($w|sort|.[18]),($w|max),($w|mean20),
   ([$s[]|.execution_ms+.planning_ms]|mean20),
   ($s.ledger_digest.execution_ms/20),($s.history_profile.execution_ms/20),(($s.range.execution_ms // 0)/20),
   ([$s[].reads]|mean20),([$s[].temp_writes]|mean20*8),
   ([$all[]|select(.rows==$n and .probe=="digest")|.ms]|median),
   ([$all[]|select(.rows==$n and .probe=="join")|.ms]|median),
   .json_bytes] | map(dec)) | @csv' "$log" > "$out/collector-summary.csv"
cat "$out/collector-summary.csv"
