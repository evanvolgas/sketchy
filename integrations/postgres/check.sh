#!/bin/bash
# Disposable fixture only. No host ports, mounts or preexisting DB connection.
set -euo pipefail
cd "$(dirname "$0")"
bin=${SKETCHY_BIN:-../../target/release/sketchy}
test -x "$bin"
command -v jq >/dev/null
container=$(docker run -d --rm --pull=never --network none -e POSTGRES_HOST_AUTH_METHOD=trust postgres:17)
results=$(mktemp -d)
trap 'docker rm -f "$container" >/dev/null; rm -f "$results/p1" "$results/p2"; rmdir "$results"' EXIT
query() {
    docker exec -i "$container" psql -U postgres -X -qAt -v ON_ERROR_STOP=1 "$@"
}
for _ in {1..120}; do
    if [[ $(query -c "SELECT 1 WHERE current_setting('listen_addresses')<>''" 2>/dev/null) = 1 ]]; then
        break
    fi
    sleep 0.25
done
query -c 'SELECT version()'
query < roles.sql
query < guard.sql
# Exercise separate sessions. A SET ROLE in the admin session would still log postgres.
query -c 'CREATE ROLE policy_job LOGIN IN ROLE sk_authority;
          CREATE ROLE writer_job LOGIN IN ROLE sk_writer;
          CREATE ROLE audit_job LOGIN IN ROLE sk_auditor;
          CREATE ROLE publish_job LOGIN IN ROLE sk_publisher;
          CREATE ROLE second_auditor LOGIN IN ROLE sk_auditor;'
session() {
    local principal=$1
    shift
    docker exec -i "$container" psql -U "$principal" -d postgres -X -qAt -v ON_ERROR_STOP=1 "$@"
}
query < fixture.sql >/dev/null
approved=3d7dfe09a2942e4f065c6f1ddb22b76b321d2064162889076ae1c5527dbd90e8
session policy_job -c "SELECT sk_guard.bootstrap('orders','day42','old',8,'$approved',300,false)"
expect() {
    if [[ "$1" != "$2" ]]; then
        echo "Expected $2 and got $1" >&2
        exit 1
    fi
}
must_fail() {
    local error
    if error=$(query -c "$1" 2>&1); then
        echo "Unexpected success on $1" >&2
        exit 1
    fi
    [[ "$error" = *"$2"* ]] || { echo "$error" >&2; exit 1; }
}
visible() {
    query -c "SET ROLE sk_reader; SELECT revision,generation,price_cents FROM sk_guard.published WHERE order_id=1"
}
expect "$(visible)" "old|8|199"
must_fail "SET ROLE sk_auditor; SELECT sk_guard.begin_audit('orders','day42','old')" 'candidate already visible'
must_fail 'SET ROLE sk_reader; SELECT * FROM sk_guard.revisions' 'permission denied'
must_fail 'SET ROLE sk_publisher; DELETE FROM sk_guard.heads' 'permission denied'
must_fail 'SET ROLE sk_writer; UPDATE sk_guard.revisions SET payload=NULL' 'permission denied'
must_fail "SET ROLE sk_observer; SELECT sk_guard.begin_audit('orders','day42','good')" 'permission denied'
must_fail "SET ROLE sk_auditor; SELECT sk_guard.publish('orders','day42','good',1,'x')" 'permission denied'
must_fail "SET ROLE sk_writer; SELECT sk_guard.stage('orders','day42','good',42,'[]')" 'revision already sealed'
must_fail "SET ROLE sk_writer; SELECT sk_guard.stage('orders','day42','bad',42,'[{}]')" 'invalid order shape'
# An identical retry may return the same digest, but cannot change a revision.
stage_retry="SET ROLE sk_writer; SELECT sk_guard.stage('orders','new','same',43,'[]')"
expect "$(session writer_job -c "$stage_retry")" "$(query -c "$stage_retry")"
expect "$(query -c "SET ROLE sk_observer; SELECT staged_by FROM sk_guard.revisions WHERE scope='new'")" writer_job
must_fail 'SET ROLE sk_reader; SELECT * FROM sk_guard.authorizations' 'permission denied'
must_fail 'SET ROLE sk_authority; DELETE FROM sk_guard.authorizations' 'permission denied'
must_fail "SET ROLE sk_writer; SELECT sk_guard.stage('orders','new','same',44,'[]')" 'revision already sealed'
# Stage in two different orders. Both deliveries must hash as one sealed multiset.
unordered='[{"order_id":2,"price_cents":100},{"order_id":1,"price_cents":null},{"order_id":1,"price_cents":10}]'
seal() {
    session writer_job -v batch="$1" <<'SQL'
SELECT sk_guard.stage('orders','unsorted','same',43,:'batch'::jsonb);
SQL
}
expect "$(seal "$unordered")" "$(seal "$(jq -c reverse <<<"$unordered")")"
expect "$(query -c "SET ROLE sk_observer; SELECT payload->0->>'price_cents',row_count
    FROM sk_guard.revisions WHERE scope='unsorted'")" "10|3"
echo "Role isolation, immutable drafts and retry checks passed"

# Verify how incomplete a successful aggregate can be under a restricted role.
query < coverage.sql
expect "$(query -c 'SET ROLE sk_observer; SELECT count(*) FROM sk_guard.coverage_demo')" 500
probe="BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY; SET LOCAL ROLE sk_observer; SET LOCAL row_security=off;"
must_fail "$probe SELECT count(*) FROM sk_guard.coverage_demo" 'row-level security policy'
must_fail "$probe SELECT count(*) FROM sk_guard.coverage_invoker" 'row-level security policy'
expect "$(query -c "$probe SELECT count(*) FROM sk_guard.coverage_subset; COMMIT")" 500
expect "$(query -c "$probe SELECT count(*) FROM sk_guard.ledger; COMMIT")" 1000
echo "Row policy detected. Filtered view still sees 500 of 1000 expected orders."

# These fixed view names are fixture constants. Use a reviewed manifest in a job.
profile() {
    local config plan counts
    config=$(jq -c --arg name "sk_guard.orders_$1" --argjson t "$2" \
        '{tick:$t,plan:{dialect:"postgres",relation:$name,tick_column:"window_id"},policy:.fields[0].policy}' contract.json)
    plan=$("$bin" call sql_plan <<<"$config" | jq -er .sql)
    counts=$(query -c "SET ROLE sk_observer; $plan" | jq -Rc 'split("|") | map(tonumber)')
    jq --argjson row "$counts" '. + {row:$row,complete:true}' <<<"$config" | "$bin" call decode
}
prior40=$(profile history 40)
prior41=$(profile history 41)
old=$(profile current 42)
candidate_a=$(profile swapped 42)
candidate_b=$(profile good 42)
expect "$candidate_a" "$candidate_b"
# The demo source and profiles are fixed until publication.
gate() {
    local revision=$1 expected=$2 material input status=0 receipt
    material=$(query -c "SET ROLE sk_observer;
        SELECT json_build_object(
          'revision',json_build_object('dataset',h.dataset,'scope',h.scope,'base_revision',h.revision,
            'base_generation',h.generation,'candidate_revision',r.revision,'candidate_digest',r.digest),
          'tick',r.tick,'expected_rows',(SELECT count(*) FROM sk_guard.ledger),
          'checks',json_build_object(
            'duplicate_keys',(SELECT count(*)-count(DISTINCT order_id) FROM sk_guard.orders_$revision),
            'unit_mismatches',(SELECT count(*) FROM sk_guard.ledger l
                FULL JOIN sk_guard.orders_$revision o USING(window_id,order_id)
                WHERE l.order_id IS NULL OR o.order_id IS NULL OR l.price_cents IS DISTINCT FROM o.price_cents)))
        FROM sk_guard.heads h JOIN sk_guard.revisions r USING(dataset,scope)
        WHERE h.dataset='orders' AND h.scope='day42' AND r.revision='$revision'")
    input=$(jq -cn --argjson m "$material" --argjson a "$prior40" --argjson b "$prior41" \
        --argjson published "$old" --argjson candidate "$(profile "$revision" 42)" \
        --arg verdict "$expected" --slurpfile policy contract.json '
        $m + {contract:$policy[0],profiles:{"price_cents.v1":{history:[$a,$b],published:$published,candidate:$candidate}}}
        | if $verdict=="hold" then del(.checks.unit_mismatches) else . end')
    receipt=$("$bin" gate <<<"$input") || status=$?
    if [[ "$expected" = pass ]]; then expect "$status" 0; else [[ "$status" -ne 0 ]] || exit 1; fi
    jq -ce --arg expected "$expected" --arg policy "$approved" '
        select(.verdict==$expected and .identity.policy_digest==$policy)' <<<"$receipt"
}
reserve() {
    session audit_job -c "SELECT sk_guard.begin_audit('orders','day42','$1')"
}
record() {
    session audit_job -v "attempt=$1" -v "receipt=$2" <<'SQL'
SELECT sk_guard.decide(:'attempt'::bigint, :'receipt'::jsonb);
SQL
}
publish() {
    session publish_job -v "attempt=$1" -v "receipt=$2" <<'SQL'
SELECT sk_guard.publish('orders','day42',:'receipt'::jsonb->'identity'->>'candidate_revision',
                        :'attempt'::bigint,:'receipt'::jsonb->>'audit_id');
SQL
}
configure() {
    session policy_job -c "SELECT sk_guard.configure('orders','day42','$1',$2)" >/dev/null
}
a=$(reserve swapped)
bad=$(gate swapped reject)
expect "$(jq -r '.violations[0]' <<<"$bad")" 'unit_mismatches has 2 violations, limit 0'
expect "$(record "$a" "$bad")" recorded
expect "$(publish "$a" "$bad")" held
b=$(reserve good)
incomplete=$(gate good hold)
expect "$(record "$b" "$incomplete")" recorded
expect "$(publish "$b" "$incomplete")" held
expect "$(visible)" "old|8|199"
echo "Rust rejected swapped prices and held missing checks, reader still sees generation 8"

c=$(reserve good)
good=$(gate good pass)
# A second credential with the same grant cannot decide the reserved attempt.
expect "$(session second_auditor -v "attempt=$c" -v "receipt=$good" <<'SQL'
SELECT sk_guard.decide(:'attempt'::bigint, :'receipt'::jsonb);
SQL
)" wrong_auditor
expect "$(record "$c" "$good")" recorded
expect "$(record "$c" "$good")" already_recorded
# Vary one publish argument on an otherwise active pass.
expect "$(publish "$c" "$(jq -c '.audit_id=("0"*64)' <<<"$good")")" held
expect "$(publish "$c" "$(jq -c '.identity.candidate_revision="swapped"' <<<"$good")")" held
d=$(reserve good)
expect "$(publish "$c" "$good")" held
expect "$(record "$c" "$good")" inactive
expect "$(record "$d" "$incomplete")" recorded
expect "$(publish "$d" "$good")" held
expect "$(visible)" "old|8|199"

id=$(reserve good)
expect "$(record "$id" "$good")" recorded
expect "$(record "$id" "$incomplete")" conflict
expect "$(publish "$id" "$good")" held
id=$(reserve good)
expect "$(record "$id" "$good")" recorded
expect "$(record "$id" "$(jq -c '.violations=["contradiction"]' <<<"$good")")" identity_mismatch
expect "$(publish "$id" "$good")" held

# Matching audit ID, verdict and revision are insufficient if any evidence changes.
id=$(reserve good)
expect "$(record "$id" "$good")" recorded
expect "$(record "$id" "$(jq -c '.warnings=["changed"]' <<<"$good")")" conflict
expect "$(publish "$id" "$good")" held
expect "$(query -c "SET ROLE sk_observer; SELECT revoked_by FROM sk_guard.attempts WHERE attempt=$id")" audit_job

for field in candidate_digest policy_digest tick expected_rows base_generation; do
    id=$(reserve good)
    changed=$(jq -c --arg k "$field" '.identity[$k] |=
        (if type=="number" then .+1 else ("0" * 64) end)' <<<"$good")
    expect "$(record "$id" "$changed")" identity_mismatch
    expect "$(publish "$id" "$good")" held
done
id=$(reserve good)
expect "$(record "$id" "$good")" recorded
expect "$(session policy_job -c "SELECT sk_guard.revoke_audit($id)")" t
expect "$(publish "$id" "$good")" held
expect "$(record "$id" "$good")" inactive

id=$(reserve good)
expect "$(record "$id" "$good")" recorded
configure "$(printf '%064d' 0)" 300
configure "$approved" 300
expect "$(publish "$id" "$good")" held
expect "$(record "$id" "$good")" inactive
echo "Supersession, mismatched evidence, revocation and policy restoration checks passed"

# Rotate approval while a publisher waits for the head. An advisory lock
# signals readiness. Only commit after PostgreSQL confirms the overlap.
id=$(reserve good)
expect "$(record "$id" "$good")" recorded
session policy_job -v "approved=$approved" >"$results/p1" <<'SQL' &
BEGIN;
SET LOCAL statement_timeout='10s';
SELECT sk_guard.configure('orders','day42',:'approved',300);
SELECT pg_advisory_xact_lock(8172);
DO $$
BEGIN
    WHILE NOT EXISTS (
        SELECT FROM pg_locks WHERE NOT granted AND pg_backend_pid() = ANY(pg_blocking_pids(pid))
    ) LOOP
        PERFORM pg_sleep(0.02);
    END LOOP;
END
$$;
COMMIT;
SQL
rotation=$!
for _ in {1..80}; do
    ready=$(query -c "SELECT EXISTS (SELECT FROM pg_locks WHERE locktype='advisory' AND objid=8172 AND granted)")
    if [[ $ready == t ]]; then break; fi
    sleep 0.05
done
expect "$ready" t
outcome=$(publish "$id" "$good")
wait "$rotation"
expect "$outcome" held
expect "$(visible)" "old|8|199"
expect "$(query -c 'SET ROLE sk_observer; SELECT count(*) FROM sk_guard.publications')" 0
echo "Policy rotation blocked a waiting publisher"

configure "$approved" 2
id=$(reserve good)
expect "$(record "$id" "$good")" recorded
# Start the publisher transaction before expiry, evaluate its guard after expiry.
result=$(session publish_job -v "attempt=$id" -v "receipt=$good" <<'SQL'
BEGIN;
SET LOCAL ROLE sk_publisher;
SELECT pg_sleep(2.1);
SELECT sk_guard.publish('orders','day42','good',:'attempt'::bigint,:'receipt'::jsonb->>'audit_id');
COMMIT;
SQL
)
expect "$(echo "$result" | tail -1)" expired
expect "$(record "$id" "$good")" expired
expect "$(visible)" "old|8|199"
echo "Expiry in an open transaction held generation 8"

configure "$approved" 300
id=$(reserve good)
good=$(gate good pass)
expect "$(record "$id" "$good")" recorded
# Overlapping role grants, SET ROLE and a login rename must not erase identity.
query -c "GRANT sk_publisher TO audit_job,policy_job; ALTER ROLE audit_job RENAME TO renamed_auditor"
for actor in renamed_auditor policy_job postgres; do
    expect "$(session "$actor" -v id="$id" -v key="$(jq -r .audit_id <<<"$good")" <<'SQL'
SET ROLE sk_publisher;
SELECT sk_guard.publish('orders','day42','good',:'id',:'key');
SQL
)" role_conflict
done
query -c "ALTER ROLE renamed_auditor RENAME TO audit_job; REVOKE sk_publisher FROM audit_job,policy_job"
expect "$(visible)" "old|8|199"
echo "A writer, authority or auditor could not publish its own decision"
# Normal version changes also cancel the attempt. To exercise each backstop
# independently, inject inconsistent fixture state and roll it all back.
for field in generation policy_generation; do
    result=$(query -v field="$field" -v id="$id" -v key="$(jq -er .audit_id <<<"$good")" <<'SQL'
BEGIN;
UPDATE sk_guard.heads SET :"field"=:"field"+1
    WHERE dataset='orders' AND scope='day42' AND active_attempt=:'id'::bigint
    RETURNING active_attempt;
SET SESSION AUTHORIZATION publish_job;
SELECT sk_guard.publish('orders','day42','good',:'id',:'key');
ROLLBACK;
SQL
)
    expect "$result" "$(printf '%s\nheld' "$id")"
    expect "$(visible)" "old|8|199"
done
# Rollback after calling publish leaves neither a pointer change nor a receipt.
result=$(session publish_job -v "attempt=$id" -v "receipt=$good" <<'SQL'
BEGIN;
SET LOCAL ROLE sk_publisher;
SELECT sk_guard.publish('orders','day42','good',:'attempt'::bigint,:'receipt'::jsonb->>'audit_id');
ROLLBACK;
SQL
)
expect "$result" applied
expect "$(visible)" "old|8|199"
expect "$(query -c 'SET ROLE sk_observer; SELECT count(*) FROM sk_guard.publications')" 0
# Two independent psql processes attempt the same delivery. Either can win.
publish "$id" "$good" >"$results/p1" &
first=$!
publish "$id" "$good" >"$results/p2" &
second=$!
wait "$first"
wait "$second"
expect "$(LC_ALL=C sort "$results/p1" "$results/p2")" "$(printf 'already_applied\napplied')"
echo "Rollback retained the prior head. Two publishing clients got one apply and one acknowledgement."
expect "$(visible)" "good|9|200"
expect "$(publish "$id" "$good")" already_applied
expect "$(query -c 'SET ROLE sk_observer; SELECT count(*) FROM sk_guard.publications')" 1
expect "$(query -c 'SET ROLE sk_reader; SELECT count(*) FROM sk_guard.published')" 1000
expect "$(query -c "SET ROLE sk_observer;
    SELECT approved_by,started_by,decided_by,published_by,length(receipt_digest),a.policy_generation
    FROM sk_guard.publications JOIN sk_guard.attempts a USING (dataset,scope,attempt)
    JOIN sk_guard.authorizations USING (dataset,scope,policy_generation,policy_digest)
    WHERE a.attempt=$id")" 'policy_job|audit_job|audit_job|publish_job|64|6'
echo "Verified policy, audit and publisher sessions for the committed generation"
echo "Applied generation 9 once, reader sees exactly 1000 rows"
