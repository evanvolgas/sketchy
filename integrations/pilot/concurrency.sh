#!/usr/bin/env bash
# One synthetic job, one read-only login, at most four simultaneous pg-audits.
set -euo pipefail
set +x
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
if [[ $# != 1 ]]; then echo "usage: bash integrations/pilot/concurrency.sh NEW_OUTPUT_DIRECTORY" >&2; exit 2; fi
for tool in docker jq openssl rustc uptime; do command -v "$tool" >/dev/null; done
mkdir -- "$1"
out=$(cd "$1" && pwd)
tmp=$(mktemp -d)
cid=''
cleanup() {
    if [[ -n $cid ]]; then docker rm -f "$cid" >/dev/null || true; fi
    rm -f "$tmp"/{sketchy,wave,job,control,stats,wall}
    rmdir "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cp "${SKETCHY_BIN:-$root/target/release/sketchy}" "$tmp/sketchy"
"$tmp/sketchy" --help | grep 'pg-audit' >/dev/null

# A single observer per wave. Read cgroup v2 counters with shell builtins.
# Sample timestamps mark receipt by the host. CPU deltas span the whole wave.
rustc --edition 2024 -o "$tmp/wave" - <<'RS'
use std::{
    env, fs,
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
    sync::{Barrier, mpsc},
    thread,
    time::{Duration, Instant},
};
const OBSERVER: &str = r#"
set -eu
cd /sys/fs/cgroup
read -r limit < memory.max
read -r budget window < cpu.max
test "$limit" = 1073741824 && test "$budget" -eq "$((2*window))" || exit 1
while read -r request; do
    read -r bytes < memory.current
    read -r peak < memory.peak
    read -r swap < memory.swap.current
    while read -r key value; do
        case "$key" in
            usage_usec) cpu=$value ;;
            nr_periods) periods=$value ;;
            nr_throttled) throttled=$value ;;
        esac
    done < cpu.stat
    while read -r key value; do
        case "$key" in
            max) hits=$value ;;
            oom) oom=$value ;;
            oom_kill) kills=$value ;;
        esac
    done < memory.events
    echo "$bytes $peak $swap $cpu $periods $throttled $hits $oom $kills"
done
"#;
fn ms(d: Duration) -> f64 { d.as_secs_f64()*1000.0 }
fn main() {
    let a = env::args().collect::<Vec<_>>();
    let n = a[2].parse::<usize>().unwrap();
    assert!(matches!(n,1|2|4));
    let expected = fs::read("control").unwrap();
    let mut observer = Command::new("docker").env_remove("SKETCHY_PG_DSN")
        .args(["exec","-i",&a[1],"sh","-c",OBSERVER])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut requests = observer.stdin.take().unwrap();
    let mut response = BufReader::new(observer.stdout.take().unwrap());
    let mut sample = || {
        writeln!(requests,"read").unwrap();
        let mut line = String::new();
        response.read_line(&mut line).unwrap();
        let values: [u64;9] = line.split_whitespace().map(|x| x.parse().unwrap())
            .collect::<Vec<_>>().try_into().expect("cgroup v2 counters unavailable");
        assert_eq!(values[6..],[0;3],"database memory limit reached");
        assert!(values[1] < 966_367_642 && values[2]==0,"container memory pressure");
        values
    };
    let ready = Barrier::new(n+1);
    let go = Barrier::new(n+1);
    let (tx,rx) = mpsc::channel();
    let before = sample();
    let cpu_start = Instant::now();
    thread::scope(|scope| {
        for _ in 0..n {
            let (tx,ready,go) = (tx.clone(),&ready,&go);
            scope.spawn(move || {
                let mut cmd = Command::new("./sketchy");
                cmd.args(["pg-audit","job"]);
                ready.wait();
                go.wait();
                let start = Instant::now();
                let output = cmd.output();
                tx.send((start,Instant::now(),output)).unwrap();
            });
        }
        drop(tx);
        ready.wait();
        let release = Instant::now();
        go.wait();
        let mut receipts = vec![];
        let mut trace = vec![];
        let mut max_gap = 0.0_f64;
        let mut prev = release;
        while receipts.len() < n {
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(result) => receipts.push(result),
                Err(mpsc::RecvTimeoutError::Disconnected) => panic!("worker failed"),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    let memory = sample()[0];
                    let now = Instant::now();
                    max_gap = max_gap.max(ms(now-prev));
                    trace.push(format!("[{:.3},{memory}]",ms(now-release)));
                    prev=now;
                }
            }
        }
        let after = sample();
        let now = Instant::now();
        max_gap = max_gap.max(ms(now-prev));
        let first = receipts.iter().map(|r|r.0).min().unwrap();
        let last = receipts.iter().map(|r|r.0).max().unwrap();
        let earliest_end = receipts.iter().map(|r|r.1).min().unwrap();
        let end = receipts.iter().map(|r|r.1).max().unwrap();
        assert!(earliest_end>last && !trace.is_empty(),"incomplete launch overlap");
        assert!(ms(end-release)<15_000.0,"excessive wave latency");
        let mut timing = vec![];
        for (start,stop,output) in receipts {
            let r = output.unwrap();
            assert!(r.status.success(),"{}",String::from_utf8_lossy(&r.stderr));
            assert!(r.stdout==expected,"receipt mismatch");
            timing.push(format!(r#"{{"start_ms":{:.4},"ms":{:.4}}}"#,ms(start-release),ms(stop-start)));
        }
        println!(r#"{{"readers":{n},"requests":[{}],"wave_ms":{:.4},"skew_ms":{:.4},"overlap_ms":{:.4},
            "cpu":{{"usage_us":{},"periods":{},"throttled":{},"span_ms":{:.4}}},
            "memory":{{"before":{},"after":{},"lifetime_peak":{},"max_gap_ms":{:.3},"samples":[{}]}}}}"#,
            timing.join(","),ms(end-release),ms(last-first),ms(earliest_end-last),
            after[3]-before[3],after[4]-before[4],after[5]-before[5],ms(now-cpu_start),
            before[0],after[0],after[1],max_gap,trace.join(","));
    });
    drop(requests);
    assert!(observer.wait().unwrap().success());
}
RS

# The database is disposable. The collector login cannot modify any source.
image=postgres@sha256:97fb53376be3e4fb1a8a61421daa69dcc3bf2fa39bda3259f5245f9a455af1a9
POSTGRES_PASSWORD=$(openssl rand -hex 24)
export POSTGRES_PASSWORD
cid=$(docker run --rm -d --memory=1g --memory-swap=1g --cpus=2 -p 127.0.0.1::5432 -e POSTGRES_PASSWORD \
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
CREATE ROLE collector LOGIN CONNECTION LIMIT 4 PASSWORD :'secret';
ALTER ROLE collector SET default_transaction_read_only=on;
REVOKE TEMP ON DATABASE postgres FROM PUBLIC;
CREATE SCHEMA demo;
GRANT USAGE ON SCHEMA demo TO collector;
CREATE TABLE demo.draft AS SELECT 42::int AS window_id, i AS order_id,
    ((i-1)%100+1)*100 AS price_cents FROM generate_series(1,100000) i;
CREATE TABLE demo.ledger AS SELECT 42::int AS window_id, i AS order_id,
    ((i-1)%100+1)*100 AS price_cents FROM generate_series(1,100000) i;
CREATE TABLE demo.history AS SELECT t AS window_id, i AS order_id,
    ((i-1)%100+1)*100 AS price_cents FROM generate_series(26,41) t
    CROSS JOIN generate_series(1,100000) i ORDER BY t,i;
CREATE INDEX ON demo.history(window_id);
GRANT SELECT ON ALL TABLES IN SCHEMA demo TO collector;
VACUUM ANALYZE demo.draft;
VACUUM ANALYZE demo.ledger;
VACUUM ANALYZE demo.history;
SQL
dsn="host=127.0.0.1 port=${address##*:} dbname=postgres user=collector password=$secret sslmode=disable"
jq '.database="postgres" | .role="collector" | .candidate="demo.draft" |
    .history="demo.history" | .ledger="demo.ledger" | .expected_rows=100000 |
    .training=[range(26;42)|{tick:.,expected_rows:100000}] |
    .contract.fields[0].policy.train=16 | del(.contract.limits.dbt_build)' \
    "$root/integrations/pilot/orders.json" > "$tmp/job"
SKETCHY_PG_DSN="$dsn" "$tmp/sketchy" pg-audit "$tmp/job" > "$tmp/control"
jq -e '.verdict=="pass" and .collection.read_only and .collection.role=="collector"
    and .collection.ledger_rows==100000 and .collection.checks.unit_mismatches==0
    and .collection.checks.duplicate_keys==0
    and (.collection.differences|length==8 and all(.[];tonumber==0))
    and (.fields["orders.price_cents.v1"].seasonal.evidence |
        .shape==0 and .reference_windows==16 and (.current.bins|add)==100000
        and (.reference.bins|add)==1600000)' "$tmp/control" >/dev/null
{
    date -u
    echo "$image"
    "$tmp/sketchy" --version
    for file in sketchy job control; do
        printf '%s SHA256 ' "$file"
        openssl dgst -sha256 < "$tmp/$file"
    done
    pg -c "SELECT version(); SHOW shared_buffers; SHOW work_mem; SHOW block_size"
    docker exec "$cid" sh -c 'cd /sys/fs/cgroup && for f in cpu.max memory.max memory.swap.max; do
        echo "$f $(cat "$f")"
    done'
} > "$out/concurrency-env.txt"

wave() {
    local round=$1 n=$2 load when
    load=$(LC_ALL=C uptime | awk -F 'load averages?: ' 'NF==2 {gsub(/,/,"",$2);split($2,a," ");print a[1]}')
    if [[ ! $load =~ ^[0-9]+([.][0-9]+)?$ ]] || (( ${load%.*} >= 56 )); then
        echo "Stopping on high or unknown host load ($load)" >&2
        exit 1
    fi
    when=$(date -u +%FT%TZ)
    pg -c 'SELECT pg_stat_statements_reset()' >/dev/null
    (cd "$tmp" && SKETCHY_PG_DSN="$dsn" ./wave "$cid" "$n") > "$tmp/wall"
    pg > "$tmp/stats" <<'SQL'
SELECT json_build_object(
    'history_calls',sum(calls) FILTER (WHERE query ILIKE '%history%'),
    'ledger_calls',sum(calls) FILTER (WHERE query ILIKE '%jsonb_agg%'),
    'history_ms',sum(total_exec_time) FILTER (WHERE query ILIKE '%history%'),
    'ledger_ms',sum(total_exec_time) FILTER (WHERE query ILIKE '%jsonb_agg%'),
    'reads',sum(shared_blks_read),'temp_writes',sum(temp_blks_written))
FROM pg_stat_statements WHERE userid='collector'::regrole;
SQL
    jq -ce --argjson n "$n" --argjson round "$round" --arg when "$when" --argjson load "$load" \
        --slurpfile db "$tmp/stats" '
        select(.readers==$n and (.requests|length)==$n and .overlap_ms>0
            and $db[0].ledger_calls==$n and $db[0].history_calls==$n) |
        {round:$round,utc:$when,load_1m:$load,sql:$db[0]} + .' "$tmp/wall"
}

for n in 1 2 4; do wave 0 "$n" >/dev/null; done
log="$out/concurrency.jsonl"
# Balance positions in a round. No replacement requests while a wave runs.
round=0
for _ in {1..4}; do
    for order in 124 142 214 241 412 421; do
        round=$((round+1))
        echo "Round $round/24, readers $order" >&2
        for k in 0 1 2; do wave "$round" "${order:k:1}" >> "$log"; done
    done
done
docker exec "$cid" sh -c 'cd /sys/fs/cgroup && cat memory.events && echo "memory.peak $(cat memory.peak)"' \
    >> "$out/concurrency-env.txt"

jq -ser '
    def median: sort | (.[length/2-1]+.[length/2])/2;
    def p95: sort | .[(length*0.95|ceil)-1];
    def mib: ./1048576;
    def dec: . * 1000 | round / 1000;
    select(length==72) |
    (["readers","waves","requests","min_ms","median_ms","p95_ms","max_ms",
      "median_wave_ms","p95_wave_ms","audits_per_second","max_skew_ms","min_overlap_ms",
      "median_before_mib","median_sample_high_mib","max_sample_mib","max_sample_gap_ms",
      "cpu_cores","throttled_period_pct","reads","temp_write_kib_per_audit",
      "mean_ledger_ms","mean_history_ms"] | @csv),
    (group_by(.readers)[] |
        [.[].requests[].ms] as $latency | [.[].wave_ms] as $time |
        [.[].memory | [.samples[][1]] | max | mib] as $high |
        ($latency|length) as $total |
        [.[0].readers,length,$total,($latency|min),($latency|median),
         ($latency|p95),($latency|max),($time|median),($time|p95),($total*1000/($time|add)),
         ([.[].skew_ms]|max),([.[].overlap_ms]|min),
         ([.[].memory.before|mib]|median),($high|median),($high|max),([.[].memory.max_gap_ms]|max),
         ([.[].cpu.usage_us]|add)/([.[].cpu.span_ms]|add)/1000,
         ([.[].cpu.throttled]|add)*100/([.[].cpu.periods]|add),
         ([.[].sql.reads]|add),([.[].sql.temp_writes]|add)*8/$total,
         ([.[].sql.ledger_ms]|add)/$total,([.[].sql.history_ms]|add)/$total] | map(dec) | @csv)' \
    "$log" > "$out/concurrency-summary.csv"
cat "$out/concurrency-summary.csv"
