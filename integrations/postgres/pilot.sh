#!/usr/bin/env bash
# Full PostgreSQL demo. Only a disposable container, synthetic data and a local CLI.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd)
bin=${SKETCHY_BIN:-$root/../../target/release/sketchy}
if [[ $# != 1 || "$bin" != /* || ! -x "$bin" ]]; then
    echo "Usage: SKETCHY_BIN=/absolute/path/to/sketchy bash integrations/postgres/pilot.sh NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
for tool in docker jq openssl; do command -v "$tool" >/dev/null; done
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
cd "$root"
# Docker publishes the test listener only on the host's IPv4 loopback.
POSTGRES_PASSWORD=$(openssl rand -hex 24)
export POSTGRES_PASSWORD
cid=$(docker run --rm --detach --pull=never -p 127.0.0.1::5432 -e POSTGRES_PASSWORD postgres:17)
unset POSTGRES_PASSWORD
trap 'docker rm -f "$cid" >/dev/null' EXIT
trap 'exit 130' INT TERM
for _ in {1..120}; do
    if docker exec "$cid" pg_isready -h 127.0.0.1 -U postgres >/dev/null; then break; fi
    sleep 0.25
done
address=$(docker port "$cid" 5432/tcp)
[[ "$address" =~ ^127\.0\.0\.1:[0-9]+$ ]] || exit 1
query() {
    docker exec -i "$cid" psql -U postgres -XqAt -v ON_ERROR_STOP=1 "$@"
}
query < roles.sql
query < guard.sql
query < fixture.sql >/dev/null
password=$(openssl rand -hex 24)
AUDITJOB_PASSWORD=$password docker exec -i -e AUDITJOB_PASSWORD "$cid" \
    psql -U postgres -XqAt -v ON_ERROR_STOP=1 <<'SQL'
\getenv secret AUDITJOB_PASSWORD
CREATE ROLE auditjob LOGIN PASSWORD :'secret' IN ROLE sk_observer;
ALTER ROLE auditjob SET default_transaction_read_only = on;
REVOKE TEMPORARY ON DATABASE postgres FROM PUBLIC;
SQL
approved=836c70388d222491fcaee42a09660a73cb6f46c79574ea48e4564e044b0e8ac8
query -c "SET SESSION AUTHORIZATION sk_authority; SELECT sk_guard.bootstrap('orders','day42','old',8,'$approved',300)" >/dev/null

# Fixture-only, fixed names. The observer inherits no permission to record a decision or publish.
run_case() {
    local scenario=$1 revision=$2 source=$3 complete=$4 verdict=$5 decision=$6
    local attempt receipt code=0 observed action=skipped expected_head='old|8|199' head
    attempt=$(query -c "SET SESSION AUTHORIZATION sk_auditor; SELECT sk_guard.begin_audit('orders','day42','$revision')")
    # Reuse the shared order-job shape, replacing the dbt mapping and policy.
    jq --slurpfile contract contract.json --arg rev "$revision" --arg src "sk_guard.orders_$source" \
       --argjson attempt "$attempt" --argjson complete "$complete" '. + {
        database:"postgres", role:"auditjob", scope:"day42", base_revision:"old", base_generation:8,
        attempt_id:$attempt,candidate_revision:$rev, complete:$complete, candidate:$src, published:"sk_guard.orders_current",
        published_rows:1000, history:"sk_guard.orders_history", ledger:"sk_guard.ledger",
        contract:$contract[0]}' ../pilot/orders.json > "$out/$scenario.job.json"
    SKETCHY_PG_DSN="host=127.0.0.1 port=${address##*:} dbname=postgres user=auditjob password=$password sslmode=disable" \
       "$bin" pg-audit "$out/$scenario.job.json" > "$out/$scenario.receipt.json" || code=$?
    # Both a successful process and an explicit pass are required for a real publication.
    if [[ "$verdict" = pass ]]; then [[ $code = 0 ]] || exit 1; else [[ $code != 0 ]] || exit 1; fi
    receipt=$(jq -ce --arg verdict "$verdict" --arg approved "$approved" '
        select(.verdict==$verdict and .identity.policy_digest==$approved and
               .collection.read_only==true and .collection.role=="auditjob")' "$out/$scenario.receipt.json")
    observed=$(query -v id="$attempt" -v r="$receipt" <<'SQL'
SET SESSION AUTHORIZATION sk_auditor;
SELECT sk_guard.decide(:'id'::bigint, :'r'::jsonb);
SQL
)
    [[ "$observed" = "$decision" ]] || exit 1
    if [[ "$code" = 0 && "$verdict" = pass && "$observed" = recorded ]]; then
        action=$(query -v rev="$revision" -v id="$attempt" -v r="$receipt" <<'SQL'
SET SESSION AUTHORIZATION sk_publisher;
SELECT sk_guard.publish('orders','day42',:'rev',:'id'::bigint,:'r'::jsonb->>'audit_id');
SQL
)
        [[ "$action" = applied ]] || exit 1
        expected_head='good|9|200'
    fi
    head=$(query -c 'SET ROLE sk_reader; SELECT revision,generation,price_cents FROM sk_guard.published WHERE order_id=1')
    [[ "$head" = "$expected_head" ]] || exit 1
    jq -cn --arg scenario "$scenario" --argjson attempt "$attempt" --arg verdict "$verdict" \
      --arg decision "$observed" --arg publish "$action" --arg visible "$head" \
      '{scenario:$scenario,attempt:$attempt,verdict:$verdict,decision:$decision,publish:$publish,
        visible:($visible|split("|")|{revision:.[0],generation:(.[1]|tonumber),first_price_cents:(.[2]|tonumber)})}' \
      | tee -a "$out/summary.jsonl"
}
run_case swapped swapped swapped true reject recorded
run_case incomplete good good false hold recorded
# The collector's input claims to be "swapped" but points to the good rows.
# The independent immutable digest must prevent this passing result from being used.
run_case misdirected swapped good true pass identity_mismatch
# Even an otherwise matching approval cannot be replayed from another attempt.
new_id=$(query -c "SET SESSION AUTHORIZATION sk_auditor; SELECT sk_guard.begin_audit('orders','day42','good')")
stale=$(query -v id="$new_id" -v r="$(cat "$out/incomplete.receipt.json")" <<'SQL'
SET SESSION AUTHORIZATION sk_auditor;
SELECT sk_guard.decide(:'id'::bigint, :'r'::jsonb);
SQL
)
[[ $stale == identity_mismatch ]] || exit 1
run_case corrected good good true pass recorded
jq -e '.collection.checks.unit_mismatches==2' "$out/swapped.receipt.json" >/dev/null
[[ $(query -c 'SET ROLE sk_observer; SELECT count(*) FROM sk_guard.publications') = 1 ]] || exit 1
[[ $(query -c 'SET ROLE sk_reader; SELECT count(*) FROM sk_guard.published') = 1000 ]] || exit 1
