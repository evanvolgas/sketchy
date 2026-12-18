#!/usr/bin/env bash
# Local regression fixture. Never takes an existing database address.
set -euo pipefail
umask 077
if [[ $# != 1 ]]; then
  echo "usage: bash integrations/dbt/demo.sh NEW_OUTPUT_DIR" >&2
  exit 2
fi

for script in "${SKETCHY_BIN:-}" "${SKETCHY_DBT_POSTCHECK:-}"; do
  if [[ -n "$script" && ( "$script" != /* || ! -x "$script" ) ]]; then
    echo "Provide absolute executable paths for optional scripts" >&2
    exit 2
  fi
done
caller=$PWD
mkdir "$1"
out=$(cd "$1" && pwd)
project=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d)
cid=''
cleanup() {
  if [[ -n "$cid" ]]; then docker rm --force "$cid" >/dev/null; fi
  rm -rf "$scratch"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
# Copy only the known project files. All dbt writes stay in scratch and out.
cp -R "$project"/{dbt_project.yml,profiles.yml,models,tests} "$scratch/"
POSTGRES_PASSWORD=$(openssl rand -hex 24)
DBT_ENV_SECRET_DEMO_PASSWORD=$(openssl rand -hex 24)
export POSTGRES_PASSWORD DBT_ENV_SECRET_DEMO_PASSWORD
cid=$(docker run --rm --detach -e POSTGRES_PASSWORD -e POSTGRES_DB=sketchy \
  -p 127.0.0.1::5432 postgres@sha256:97fb53376be3e4fb1a8a61421daa69dcc3bf2fa39bda3259f5245f9a455af1a9)
unset POSTGRES_PASSWORD
for _ in {1..60}; do
  if docker exec "$cid" pg_isready -U postgres -d sketchy -h 127.0.0.1 >/dev/null; then break; fi
  sleep 1
done
SKETCHY_DEMO_PORT=$(docker port "$cid" 5432/tcp)
[[ $SKETCHY_DEMO_PORT = 127.0.0.1:* ]] || exit 1
export SKETCHY_DEMO_PORT=${SKETCHY_DEMO_PORT##*:}
admin() {
  docker exec -i "$cid" psql -XqAt -U postgres -d sketchy -v ON_ERROR_STOP=1 "$@"
}
auditor_password=$(openssl rand -hex 24)
SKETCHY_DEMO_AUDITOR_PASSWORD=$auditor_password docker exec -i \
  -e DBT_ENV_SECRET_DEMO_PASSWORD -e SKETCHY_DEMO_AUDITOR_PASSWORD "$cid" \
  psql -XqAt -U postgres -d sketchy -v ON_ERROR_STOP=1 < "$project/bootstrap.sql"
cd "$scratch"
export DBT_SEND_ANONYMOUS_USAGE_STATS=false
export DBT_VERSION_CHECK=false
scenarios=(valid failed omitted)
if [[ ${SKETCHY_DEMO_PRESSURE:-0} == 1 ]]; then
  scenarios+=(empty changed masked)
fi
guard=${SKETCHY_DEMO_GUARD:-0}
if [[ $guard == 1 ]]; then
  [[ -n ${SKETCHY_DBT_POSTCHECK:-} && -n ${SKETCHY_BIN:-} ]] || exit 1
  source "$project/../pilot/guard.sh"
  guard_start
  scenarios=(failed omitted empty changed masked valid)
fi
for scenario in "${scenarios[@]}"; do
  cp "$project/dbt_project.yml" dbt_project.yml
  options=()
  rows=1000
  case $scenario in
    valid) schema=draft_42; expected=0 ;;
    failed) schema=draft_43; expected=1; options+=(--vars '{"swap_prices":true}') ;;
    omitted) schema=draft_44; expected=0; options+=(--exclude ledger_matches) ;;
    changed) schema=draft_47; expected=0 ;;
    empty) schema=draft_45; expected=0; rows=0; options+=(--empty) ;;
    masked)
      # Demonstrate how a test wrapper can change failure accounting
      # without changing the inner SQL returned in compiled_code.
      schema=draft_46; expected=0; options+=(--vars '{"swap_prices":true}')
      printf "\ndata_tests:\n  sketchy_demo:\n    ledger_matches:\n      +fail_calc: 'count(*) filter (where order_id > 10)'\n" >> dbt_project.yml
      ;;
  esac
  export SKETCHY_DEMO_SCHEMA=$schema
  admin -c "create schema $schema authorization builder"
  dest="$out/$scenario"
  mkdir "$dest"
  code=0
  uv run --isolated --no-project --python 3.12 --with dbt-core==1.11.17 --with dbt-postgres==1.11.0 \
    dbt --no-version-check --no-send-anonymous-usage-stats --no-partial-parse --log-format json \
    build --profiles-dir "$scratch" --project-dir "$scratch" --target-path "$dest" \
    ${options[@]+"${options[@]}"} > "$dest/events.jsonl" || code=$?
  echo "$code" > "$dest/exit_code"
  if [[ "$code" != "$expected" || ! -f "$dest/run_results.json" ]]; then
    echo "$scenario exited $code. Check $dest/events.jsonl" >&2
    exit 1
  fi
  id=$(jq -esr '[.[].info.invocation_id | select(. != null and . != "")] | unique |
                  if length == 1 then .[0] else error("ambiguous invocation") end' "$dest/events.jsonl")
  jq -n --arg id "$id" --arg schema "$schema" '{
    model:"model.sketchy_demo.orders", tests:["test.sketchy_demo.unique_order_keys","test.sketchy_demo.ledger_matches"],
    database:"sketchy",schema:$schema,alias:"orders",invocation_id:$id
  }' > "$dest/policy.json"
  printf '%s (exit %s)\n' "$scenario" "$code"
  jq -r '.results[] | [.unique_id, .status, .failures] | @tsv' "$dest/run_results.json"
  if [[ $scenario == changed ]]; then
    # Simulate concurrent changes in the gap after green tests and before sealing.
    admin -c "set role builder; update $schema.orders
              set price_cents = case order_id when 1 then 200 else 100 end
              where order_id in (1,2)"
  fi
  # End the builder's access before handing the table to a read-only auditor.
  admin -c "alter table $schema.orders owner to postgres;
            alter schema $schema owner to postgres;
            grant usage on schema $schema to auditor;
            grant select on $schema.orders to auditor"
  [[ "$(admin -c "select has_table_privilege('builder','$schema.orders','update')
                        or has_schema_privilege('builder','$schema','create')
                        or has_table_privilege('auditor','$schema.orders','update')")" == f ]] || exit 1
  # Verify the database independently of dbt's reported status.
  mismatches=0
  case $scenario in
    failed|masked|changed) mismatches=2 ;;
    empty) mismatches=1000 ;;
  esac
  [[ "$(admin -c "select count(*) from $schema.orders where window_id=42")" == "$rows" ]] || exit 1
  [[ "$(admin -c "select count(*) from $schema.orders d full join input.price_ledger l using(order_id)
                    where d.price_cents is distinct from l.price_cents")" == "$mismatches" ]] || exit 1
  [[ "$(admin -c "select has_schema_privilege('consumer','$schema','usage')")" == f ]] || exit 1
  [[ "$(admin -c 'set role consumer; select count(*) from published.orders where window_id=41')" == 1000 ]] || exit 1
  printf 'Verified %s draft rows, %s ledger mismatches, consumer still on window 41.\n' "$rows" "$mismatches"
  if [[ $guard == 1 ]]; then attempt=$(guard_stage); fi
  if [[ -n ${SKETCHY_DBT_POSTCHECK:-} ]]; then
    (
      cd "$caller"
      unset DBT_ENV_SECRET_DEMO_PASSWORD
      export SKETCHY_DBT_ATTEMPT=${attempt:-null}
      export SKETCHY_DBT_DIR=$dest SKETCHY_DBT_SCENARIO=$scenario SKETCHY_DBT_SCHEMA=$schema
      export SKETCHY_PG_DSN="postgres://auditor:$auditor_password@127.0.0.1:$SKETCHY_DEMO_PORT/sketchy?sslmode=disable"
      "$SKETCHY_DBT_POSTCHECK"
    )
  fi
  if [[ $guard == 1 ]]; then guard_commit; fi
done
if [[ -n ${SKETCHY_BIN:-} ]]; then
  unset DBT_ENV_SECRET_DEMO_PASSWORD
  bash "$project/check.sh" "$SKETCHY_BIN" "$out"
fi
