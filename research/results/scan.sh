#!/usr/bin/env bash
# Run from the project root after cargo build --release --locked.
set -euo pipefail
image=postgres@sha256:97fb53376be3e4fb1a8a61421daa69dcc3bf2fa39bda3259f5245f9a455af1a9
cid=$(docker run --rm --detach --network none -e POSTGRES_HOST_AUTH_METHOD=trust "$image" -c shared_buffers=256MB)
trap 'docker rm -f "$cid" >/dev/null' EXIT
for attempt in {1..60}; do
    if docker exec "$cid" pg_isready -U postgres -h 127.0.0.1 >/dev/null; then break; fi
    sleep 1
done
run_sql() {
    docker exec -i "$cid" psql -X -qAt -v ON_ERROR_STOP=1 -U postgres <<SQL
SET max_parallel_workers_per_gather = 0;
SET jit = off;
SET statement_timeout = '45s';
$1;
SQL
}
run_sql 'SELECT version(); SHOW shared_buffers'
for rows in 100000 1000000; do
    run_sql "DROP TABLE IF EXISTS orders;
        CREATE TABLE orders AS SELECT 42 AS window_id,
        CASE i % 1024 WHEN 1020 THEN NULL WHEN 1021 THEN 'NaN'::float8
        WHEN 1022 THEN 'inf'::float8 WHEN 1023 THEN '-inf'::float8
        ELSE (i % 1024)::float8 END AS price
        FROM generate_series(0, $rows - 1) AS t(i);
        VACUUM ANALYZE orders"
    for bins in 2 8 16 32 128; do
        cuts=$(jq -cn --argjson n "$bins" '[range(1;$n) * (1024 / $n)]')
        request=$(jq -c --argjson cuts "$cuts" '.layout.cuts=$cuts |
            {policy:.,plan:{dialect:"postgres",relation:"orders",tick_column:"window_id"},tick:42}' examples/stream-policy.json)
        plan=$(target/release/sketchy call sql_plan <<<"$request" | jq -er '.sql')
        actual=$(run_sql "$plan")
        if ((bins >= 16)); then
            [[ "$plan" = *width_bucket* ]]
            original=$(cat "research/results/scan-original-$bins.sql")
            [[ "$actual" = "$(run_sql "$original")" ]]
            # Exercise an empty result, a very sparse profile and an all-null slice.
            for predicate in ' AND false' ' AND price < 1' ' AND price IS NULL'; do
                subset=${plan/\"window_id\" = 42/\"window_id\" = 42$predicate}
                [[ "$subset" != "$plan" ]]
                reference=$(run_sql "$original$predicate")
                measured=$(run_sql "$subset")
                [[ -n "$reference" && "$reference" = "$measured" ]]
            done
            printf -v "original_$bins" '%s' "$original"
        fi
        # Verify each cell by enumerating the 1,024 distinct residues in the generator.
        jq -en --arg data "$actual" --argjson n "$bins" --argjson r "$rows" '
          def weight: (($r / 1024) | floor) + (if . < $r % 1024 then 1 else 0 end);
          ([$r,(1020|weight),([range(1021;1024)|weight]|add)] +
           [range(0;$n) as $b | [range(1020)|select((. * $n / 1024|floor)==$b)|weight]|add])
            == ($data|split("|")|map(tonumber))' >/dev/null
        printf -v "sql_$bins" '%s' "$plan"
    done
    baseline='SELECT count(*) FROM orders WHERE window_id=42'
    [[ "$(run_sql "$baseline")" = "$rows" ]]
    echo "Verified all profiles for $rows rows"
    order=(baseline sql_2 sql_8 original_16 sql_16 original_32 sql_32 original_128 sql_128)
    for round in {1..7}; do
        for ((i=0; i<${#order[@]}; i++)); do
            name=${order[(i+round-1)%${#order[@]}]}
            run_sql "EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) ${!name}" |
              jq -ce --arg name "$name" --argjson round "$round" --argjson rows "$rows" '
                .[0] | {rows:$rows,method:$name,trial:$round,ms:."Execution Time",
                  hits:.Plan."Shared Hit Blocks",reads:.Plan."Shared Read Blocks",
                  scans:[.Plan|recurse(.Plans[]?)|select(."Node Type"=="Seq Scan")|."Actual Rows"]} |
                select(.scans==[$rows] and .reads==0)'
        done
    done
done
