# Source-side profiles across five SQL backends

One wrong window can swamp a detector. A late shipment of rows changes both counts and mix, a new collation can merge categories, and an Iceberg rewrite can change the input during a retry. Start by making those conditions explicit. [The Rust planner](../src/sql.rs) returns a single aggregate statement for one field and tick. A caller running near the source executes it with a restricted identity. Sketchy accepts its count vector, so raw source values stay at the source. This SQL adapter does not manage driver sessions, issue credentials, execute queries or certify window completeness.

## End-to-end example

Use the following input with `sql_plan` over MCP or HTTP, or save it to `request.json` and run `cargo run -- call sql_plan < request.json`. Equivalent plans for the other backends appear below. The examples assume an upstream relation assigning each invoice line an integer `window_id` under a fixed, versioned UTC calendar.

```json
{
  "policy": {
    "series": "invoice_lines.price_usd.v1",
    "layout": {"column": "price", "cuts": [0, 10, 100]},
    "train": 8, "min_rows": 200, "period": 7,
    "open_after": 2, "close_after": 2,
    "rules": [{"signal": "tail", "threshold": 0.1, "action": "review"}]
  },
  "tick": 42,
  "plan": {"dialect": "postgres", "relation": "raw.orders", "tick_column": "window_id"}
}
```

1. Verify the expected source, schema, column types, currency, grain, visibility, cadence and completeness marker. Use a read-only runner restricted to approved relations. Reject arbitrary incoming SQL. Execute the generated `sql` after checking its query plan and cost.
2. Require exactly one row from that execution. For example, `[1000,20,1,9,600,300,70]` means 1,000 rows, 20 nulls, 1 nonfinite, and 9, 600, 300, 70 valid prices in the four bins. A price exactly 100 falls into the final bin. Its conditional share here is 70 / 979 = 7.15%.
3. Pass the same request object to `decode`, adding `"row":[1000,20,1,9,600,300,70]` and `"complete":true` only after independent verification. The Rust method `Plan::decode` assumes finality. The MCP/API operation requires a separate completeness flag. The decoder checks result width, representability and `COUNT(*) = nulls + invalid + sum(bins)`. It cannot detect swaps of same-width rows or discrepancies in the input population. Keep a run ledger tying SQL, plan, series, policy version, tick, query ID, source version, schema and closure proof to the result.
4. Pass the resulting window to `replay` with prior windows in ascending tick order. A verified empty window is an all-zero row with `complete=true`. A query failure, expired snapshot or missing partition supplies **no evidence of zero rows**. Return a collection error and a gap or explicit incomplete window. Never use an unverified empty result to train, open or close an incident.

## Backend choices and verification

| Dialect | Example plan fields besides `dialect` | Collection constraint | Verification here |
|---|---|---|---|
| `postgres` | `"relation":"raw.orders","tick_column":"window_id"` | A [read-committed statement](https://www.postgresql.org/docs/current/transaction-iso.html) has one visibility snapshot. For several fields use a shared repeatable-read transaction or a frozen relation, and check replica lag before scheduling. | PostgreSQL 17 in Docker |
| `mysql` | `"relation":"raw.orders","tick_column":"window_id"` | Require typed, finite numerics and InnoDB. [Consistent reads](https://dev.mysql.com/doc/refman/8.4/en/innodb-consistent-read.html) can have different snapshots under different isolation levels. Start a fresh read transaction for each scheduled collection. | MySQL 8.4 in Docker |
| `snowflake` | `"relation":"DWH.RAW.ORDERS","tick_column":"WINDOW_ID"` | Set layout column to `PRICE` for a normally created uppercase name. [Quoted identifiers](https://docs.snowflake.com/en/sql-reference/identifiers-syntax) preserve case by default. Supply a published immutable relation and enforce a [statement timeout](https://docs.snowflake.com/en/sql-reference/parameters#statement-timeout-in-seconds). | Generated SQL checked, no warehouse execution |
| `bigquery` | `"relation":"my-project.raw.orders","tick_column":"window_id"` | Use GoogleSQL. Check pruning with a [dry run and bytes cap](https://docs.cloud.google.com/bigquery/docs/best-practices-costs). If a view computes tick from timestamps, inspect the actual scan before scheduling. | Generated SQL checked, no warehouse execution |
| `iceberg` | `"relation":"lake.raw.orders","tick_column":"window_id","snapshot_id":"8954597067493422955"` | Trino's [Iceberg connector](https://trino.io/docs/current/connector/iceberg.html#time-travel-queries) handles table state through `FOR VERSION AS OF`. Pin a published snapshot per run and retry. Reject expired IDs. A positive signed-64-bit decimal string preserves precision through JSON clients. | See snapshot test below |

## Cross-engine consistency

- **Numeric inputs.** Supply typed binary64 values or integers exactly representable in binary64. Do not send dirty strings through implicit numeric casts. For money use integer minor units and adjust cuts. The planner casts both value and cuts to each dialect's double type. Nonfinite values count as invalid via [PostgreSQL special values](https://www.postgresql.org/docs/current/datatype-numeric.html), [Snowflake special values](https://docs.snowflake.com/en/sql-reference/data-types-numeric), [BigQuery predicates](https://docs.cloud.google.com/bigquery/docs/reference/standard-sql/mathematical_functions#is_inf) or [Trino is_finite](https://trino.io/docs/current/functions/math.html#is_finite). MySQL requires finite input and emits zero invalids. Decimal-to-binary conversion near boundaries merits source-specific tests.
- **Categorical inputs.** Supply variable-width Unicode text. Byte equality separates `UK`, `uk` and `UK ` even under case-insensitive source collations. SQL uses [PostgreSQL binary conversion](https://www.postgresql.org/docs/current/functions-binarystring.html), [MySQL binary casts](https://dev.mysql.com/doc/refman/8.4/en/cast-functions.html) and [hex literals](https://dev.mysql.com/doc/refman/8.4/en/hexadecimal-literals.html), [Snowflake TO_BINARY](https://docs.snowflake.com/en/sql-reference/functions/to_binary), [BigQuery BYTES](https://docs.cloud.google.com/bigquery/docs/reference/standard-sql/conversion_functions#cast_as_bytes) and [FROM_HEX](https://docs.cloud.google.com/bigquery/docs/reference/standard-sql/string_functions#from_hex), or [Trino UTF-8](https://trino.io/docs/current/functions/string.html#to_utf8) and [binary functions](https://trino.io/docs/current/functions/binary.html#from_hex). Normalize Unicode upstream only if deliberately specified. All unknown non-null values, including SQL empty strings, enter OTHER. CSV treats empty fields as null, so normalize those explicitly before comparing CSV with SQL. A shift entirely within OTHER is invisible. Choose reviewed dictionary levels or monitor an explicit derived flag for costly rare states.
- **Scope.** Name components use ASCII letters, digits and underscores, begin with a letter or underscore, and have at most 63 characters to avoid [PostgreSQL truncation](https://www.postgresql.org/docs/current/sql-syntax-lexical.html). A three-part BigQuery path also permits project hyphens. No free-form predicates or joins. Publish a curated relation to define slices, handle malformed values or construct ticks. A layout accepts up to 1,024 cuts or levels. SQL additionally limits individual labels to 1 KiB and all labels to 64 KiB. Start small and test each engine's planning limits. Hex encoding is reversible. Treat policies, query logs and rare counts as sensitive.

## What to measure before rollout

[Google's query optimization engineering guide](https://cloud.google.com/blog/topics/developers-practitioners/bigquery-admin-reference-guide-query-optimization) motivates projection and early filtering. Each generated statement references only the field and tick. A small result can still cost a full-table scan. Collecting 100 fields individually every hour generates 2,400 statements/day. If each scans 10 GiB, that is 23.44 TiB/day. Enforce per-source concurrency limits, check scanned bytes and query duration, and use `sql_batch` for compatible fields if repeat scans dominate. Most plans emit one conditional count per bin, so CPU work can also grow with dictionary size. For one numeric PostgreSQL field with at least 16 bins, the planner instead assigns rows with [width_bucket and sorted lower bounds](https://www.postgresql.org/docs/17/functions-math.html), groups once, then pivots the group counts. NULL and nonfinite values get separate groups. The grouped sum recovers the total. [The PostgreSQL experiment](scan.md) compares both plans. The crossover can vary with hardware and workload.

[Trino's engineering article on snapshots](https://trino.io/blog/2021/07/30/iceberg-concurrency-snapshots-spec.html) explains why a pinned Iceberg snapshot is useful during retries. Follow current connector syntax. Accept a new snapshot after a correction only through explicit chronological replay. An Iceberg snapshot ID conveys table version, while the producer separately verifies the scheduled event window closed.

## Reproduce

The SQL suite includes four live container tests across three engines, including a [two-pass PostgreSQL refinement](resolution.md). In a separate offline check, `sqlparser` 0.64.0's `SnowflakeDialect` and `BigQueryDialect` each parsed one numeric and one categorical statement emitted by the CLI. That checks syntax only. Engine-specific typing, expression evaluation, permissions, cost and physical plans remain unverified on both cloud engines.

```sh
cargo test --test sql
cargo test --test sql -- --ignored --test-threads=1
```

The second command starts disposable [Docker integration fixtures](../tests/sql.rs) using PostgreSQL 17, MySQL 8.4 and Trino 484. They expose no host ports or external database credentials. PostgreSQL and MySQL test the same numeric and Unicode categorical profiles as the CSV path, including exact cut ties, case, trailing spaces, empty windows and PostgreSQL nonfinite prices. Trino uses a temporary [JDBC Iceberg catalog](https://trino.io/docs/current/object-storage/metastores.html#jdbc-catalog) and local files. It must return both original rows from the pinned snapshot after a delete makes the latest count one. Repeat these fixtures on Snowflake and BigQuery before trusting those dialects for incidents. Source links checked 2026-12-17.

## Multiple fields on the same population

Use `sql_batch` with one plan, one tick and an ordered array of `policies` with distinct series IDs. With no result supplied it returns one aggregate SELECT. With `row`, `complete` and the returned `plan_id` supplied it returns one window per policy, in order. The row starts with exactly one total, then null count, invalid count and ordered bins **per field**. Each must reconcile independently to the same total. One failure rejects the whole batch. Preserve column order and check result aliases before dropping them. Do not concatenate outputs from independent queries.

The planner caps a statement at 32 policies, 1,000 result columns and 512 KiB. These are implementation limits. Engine and account limits may be tighter. Grouping fields removes round trips and shares a statement snapshot. Check actual scan costs and query plans on the target engine. No performance gain is guaranteed.
