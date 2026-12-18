#!/usr/bin/env bash
# Exercise the complete release and observation loop on disposable orders.
set -euo pipefail
set +x
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
bin=${SKETCHY_BIN:-"$root/target/release/sketchy"}
[[ $# -ge 1 && $# -le 2 && -x $bin && $bin = /* ]] || { echo 'usage: bash integrations/pilot/cycle.sh NEW_DIRECTORY [--live]' >&2; exit 2; }
count=18
interval=0
if [[ $# == 2 ]]; then
    [[ $2 == --live ]]
    count=180
    interval=30
fi
mkdir -- "$1"
out=$(cd "$1" && pwd)
cp "$bin" "$out/sketchy"
bin="$out/sketchy"
cd "$root"
POSTGRES_PASSWORD=$(openssl rand -hex 24)
export POSTGRES_PASSWORD
cid=$(docker run --rm --detach -p 127.0.0.1::5432 -e POSTGRES_PASSWORD postgres@sha256:97fb53376be3e4fb1a8a61421daa69dcc3bf2fa39bda3259f5245f9a455af1a9)
unset POSTGRES_PASSWORD
trap 'docker rm -f "$cid" >/dev/null' EXIT
trap 'exit 130' INT TERM
for _ in {1..120}; do
    if docker exec "$cid" pg_isready -h 127.0.0.1 -U postgres >/dev/null; then break; fi
    sleep 0.25
done
address=$(docker port "$cid" 5432/tcp)
[[ "$address" =~ ^127\.0\.0\.1:[0-9]+$ ]]
query() { docker exec -i "$cid" psql -U postgres -XqAt -v ON_ERROR_STOP=1 "$@"; }
query < integrations/postgres/roles.sql
query < integrations/postgres/guard.sql
password=$(openssl rand -hex 24)
# A reviewed fixture hash covers the contract, auditor login and ledger version.
approved=e6aeef03f8403fefbcca851bfd78b67fdc1c173cc7f55ac2fad791696899ca5d
AUDITJOB_PASSWORD=$password docker exec -i -e AUDITJOB_PASSWORD "$cid" psql -U postgres -XqAt -v ON_ERROR_STOP=1 -v approved="$approved" <<'SQL' >/dev/null
\getenv secret AUDITJOB_PASSWORD
CREATE ROLE auditjob LOGIN PASSWORD :'secret';
ALTER ROLE auditjob SET default_transaction_read_only=on;
REVOKE TEMPORARY ON DATABASE postgres FROM PUBLIC;
CREATE SCHEMA pilot;
CREATE TABLE pilot.history AS SELECT i AS order_id, t AS window_id, 100*(1+(i-1)%100) AS price_cents
    FROM generate_series(1,1000) i CROSS JOIN generate_series(1,182) t;
CREATE TABLE pilot.draft (LIKE pilot.history);
CREATE TABLE pilot.ledger (LIKE pilot.history, sketchy_version bigint);
CREATE TABLE pilot.closes (ledger text, tick bigint, version bigint, closed boolean, expected_rows bigint);
GRANT USAGE ON SCHEMA pilot TO auditjob;
GRANT SELECT ON ALL TABLES IN SCHEMA pilot TO auditjob;
SELECT jsonb_agg(jsonb_build_object('order_id',order_id,'price_cents',price_cents) ORDER BY order_id)::text AS payload
FROM pilot.history WHERE window_id=2
\gset
SET ROLE sk_writer;
SELECT sk_guard.stage('orders','demo','r2',2,:'payload'::jsonb);
RESET ROLE;
SET ROLE sk_authority;
SELECT sk_guard.bootstrap('orders','demo','r2',1,:'approved',300);
SQL
base=r2
gen=1
start=$(date +%s)
echo "$start" > "$out/start"
for ((i=1;i<=count;i++)); do
    tick=$((i+2))
    phase=$(((i-1)%18+1))
    scenario=ordinary
    verdict=pass
    expected=null
    impact=false
    impact_id=null
    action=applied
    case $phase in
        2) scenario=swap; verdict=reject; expected=owner ;;
        3|13|18) scenario=corrected; expected=resolve ;;
        4) scenario=stale; verdict=hold ;;
        5) scenario=open; verdict=hold; expected=owner ;;
        6) scenario=discount; expected=resolve ;;
        7|8|9|10) scenario=unit; verdict=reject
            if [[ $phase == 7 ]]; then expected=owner; elif [[ $phase == 9 ]]; then expected=page; fi ;;
        11|12) scenario=revoked; action=held ;;
        14|15|16) scenario=reader; impact=true; impact_id=$((i-phase+14))
            if [[ $phase != 15 ]]; then expected=page; impact_id=$i; fi ;;
        17) scenario=unknown; impact=null ;;
    esac
    if [[ $verdict != pass ]]; then action=skipped; fi
    delay=$((start+i*interval-$(date +%s)))
    if ((delay>0)); then sleep "$delay"; fi
    attempt=$(query -v t="$tick" -v s="$scenario" -v rev="r$tick" <<'SQL'
BEGIN;
TRUNCATE pilot.draft,pilot.ledger,pilot.closes;
INSERT INTO pilot.draft SELECT order_id,:t,
    CASE WHEN :'s'='swap' AND order_id IN (1,2) THEN 300-price_cents
         WHEN :'s'='unit' AND order_id=2 THEN price_cents*100
         WHEN :'s' IN ('stale','open','discount') THEN price_cents*4/5
         ELSE price_cents END FROM pilot.history WHERE window_id=2;
INSERT INTO pilot.ledger SELECT order_id,:t,CASE WHEN :'s'='discount' THEN price_cents*4/5 ELSE price_cents END,
    CASE WHEN :'s'='stale' THEN 1 ELSE 2 END FROM pilot.history WHERE window_id=2;
INSERT INTO pilot.closes VALUES ('pilot.ledger',:t,CASE WHEN :'s'='stale' THEN 1 ELSE 2 END,:'s'<>'open',1000);
SELECT jsonb_agg(jsonb_build_object('order_id',order_id,'price_cents',price_cents) ORDER BY order_id)::text AS payload
FROM pilot.draft
\gset
SET LOCAL ROLE sk_writer;
SELECT sk_guard.stage('orders','demo',:'rev',:t,:'payload'::jsonb) AS hash
\gset
SET LOCAL ROLE sk_auditor;
SELECT sk_guard.begin_audit('orders','demo',:'rev');
COMMIT;
SQL
)
    jq --arg base "$base" --arg rev "r$tick" --argjson gen "$gen" --argjson t "$tick" --argjson attempt "$attempt" '
      del(.contract.limits.dbt_build) | . + {database:"postgres",role:"auditjob",candidate:"pilot.draft",
        history:"pilot.history",ledger:"pilot.ledger",ledger_guard:{manifest:"pilot.closes",version:2},
        training:[{tick:($t-2),expected_rows:1000},{tick:($t-1),expected_rows:1000}],tick:$t,attempt_id:$attempt,
        base_revision:$base,base_generation:$gen,candidate_revision:$rev}' integrations/pilot/orders.json > "$out/job"
    code=0
    SKETCHY_PG_DSN="host=127.0.0.1 port=${address##*:} dbname=postgres user=auditjob password=$password sslmode=disable" \
       "$bin" pg-audit "$out/job" > "$out/receipt" 2> "$out/decision.log" || code=$?
    if [[ $verdict == pass ]]; then [[ $code == 0 ]]; else [[ $code != 0 ]]; fi
    receipt=$(jq -ce --arg v "$verdict" --arg policy "$approved" 'select(.verdict==$v and .identity.policy_digest==$policy)' "$out/receipt")
    outcome=$(query -v id="$attempt" -v r="$receipt" <<'SQL'
SET ROLE sk_auditor;
SELECT sk_guard.decide(:'id'::bigint,:'r'::jsonb);
SELECT sk_guard.decide(:'id'::bigint,:'r'::jsonb);
SQL
)
    [[ $outcome == $'recorded\nalready_recorded' ]]
    if [[ $scenario == revoked ]]; then
        [[ $(query -c "SET ROLE sk_authority; SELECT sk_guard.revoke_audit($attempt)") == t ]]
    fi
    if [[ $verdict == pass ]]; then
        apply=$(query -v id="$attempt" -v rev="r$tick" -v audit="$(jq -er .audit_id "$out/receipt")" <<'SQL'
SET ROLE sk_publisher;
SELECT sk_guard.publish('orders','demo',:'rev',:'id'::bigint,:'audit');
SELECT sk_guard.publish('orders','demo',:'rev',:'id'::bigint,:'audit');
SQL
)
        if [[ $action == applied ]]; then
            [[ $apply == $'applied\nalready_applied' ]]
            gen=$((gen+1))
            base="r$tick"
        else
            [[ $apply == $'held\nheld' ]]
        fi
    fi
    [[ $(query -c 'SET ROLE sk_reader; SELECT revision,generation,count(*) FROM sk_guard.published GROUP BY 1,2') == "$base|$gen|1000" ]]
    query -v dataset=orders -v scope=demo -v attempt="$attempt" < integrations/pilot/visible.sql > "$out/head"
    if [[ $action == applied ]]; then [[ -s "$out/head" ]]; else [[ ! -s "$out/head" ]]; fi
    jq -n --argjson t "$tick" --slurpfile r "$out/receipt" --slurpfile h "$out/head" --argjson impact "$impact" --argjson id "$impact_id" '
      {dataset:"orders",scope:"demo",tick:$t,receipt:$r[0],visible:$h[0],incident:false,impact_confirmed:$impact,impact_generation:$id}' |
        "$bin" call release_observation > "$out/obs"
    jq -n --slurpfile obs "$out/obs" '{dataset:"orders",owner:"demo",last_good_tick:2,warn_after_ticks:2,page_after_ticks:3,observations:$obs}' > "$out/schedule"
    "$bin" journal record "$out/journal.db" demo < "$out/schedule" > "$out/event"
    "$bin" journal record "$out/journal.db" demo < "$out/schedule" | jq -e '.duplicates==1 and .events==[]' >/dev/null
    [[ $(jq -r '.events[0].route' "$out/event") == "$expected" ]]
    jq -cn --argjson t "$tick" --argjson now "$(date +%s)" --arg s "$scenario" --arg action "$action" \
      --arg base "$base" --argjson g "$gen" --slurpfile o "$out/obs" --slurpfile e "$out/event" '
      {tick:$t,unix:$now,scenario:$s,publication:$action,head:$base,generation:$g,
       observation:$o[0],event:$e[0].events[0]}' >> "$out/log.jsonl"
done
[[ $(query -c 'SET ROLE sk_observer; SELECT count(*) FROM sk_guard.publications') == $((gen-1)) ]]
echo "Verified $count release attempts and $((gen-1)) commits."
