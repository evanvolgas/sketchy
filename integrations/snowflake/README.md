# Try a Snowflake release audit

An orders team is replacing one daily partition. Two prices have landed on the wrong orders. Every price bucket still matches the live version. An independent ledger can identify both discrepancies before anyone promotes the draft.

This example compiles a **read-only Snowflake SELECT** and accepts a **single CSV row of aggregate counts**. It uses Sketchy's [Rust planner](../../src/sql.rs), count decoder and [WAP engine](../../src/wap.rs). It never opens a network connection, publishes data or sends an alert. The owner runs the query with their own read-only job. All outputs are advisory.

## Try it offline

From the repository root, with a Rust toolchain supporting edition 2024, run the following.

```sh
cd integrations/snowflake
cargo build --locked
shadow=./target/debug/sketchy-snowflake-shadow
"$shadow" audit swapped < mock/swapped.csv
```

The CSVs in [mock](mock/swapped.csv) are **synthetic observations from DuckDB**, included so this works without a warehouse. The output includes a nested `receipt`. The swapped example returns `"verdict":"reject"` and `"ledger_reconciliation has 2 violations, limit 0"`.

| Scenario | Expected verdict | Why |
|---|---|---|
| `clean` | pass | All ten orders reconcile. Seven prices below $5, two from $5 to under $100, one at least $100. |
| `swapped` | reject | The same seven, two and one counts. Order 1 and order 9 received each other's prices. |
| `unverified` | hold | The counts look fine. The producer has not attested that the evidence is final. |

```sh
for scenario in clean swapped unverified
do
  "$shadow" audit "$scenario" < "mock/$scenario.csv"
done
```

`audit` exits successfully for any calculated verdict, including a reject. An error means the run lacks a usable result. **Never use this program's exit code as publication permission.** A hold, reject or failed collection can be recorded without interrupting a person. Use an independent watch on last verified publication time.

To use the [root API](../../research/api.md) directly, `request` writes the exact argument object for MCP `audit`, HTTP `POST /v1/audit`, or the root CLI. It omits the shadow wrapper. Preserve the job identity, plan ID, source metadata, mock designation and original result alongside this input.

```sh
# With the root release binary already built
"$shadow" request swapped < mock/swapped.csv | ../../target/release/sketchy call audit
```

## Trial in a Snowflake sandbox

Create the SQL file locally and review it. The demo is self-contained and uses [VALUES](https://docs.snowflake.com/en/sql-reference/constructs/values). It requires no application installation, test tables or DDL.

```sh
work=$(mktemp -d)
"$shadow" plan swapped > "$work/check.sql"
```

An authorized operator can run the SELECT in a Snowflake worksheet and export CSV including uppercase headers, or use the following [Snowflake CLI](https://docs.snowflake.com/en/developer-guide/snowflake-cli/command-reference/sql-commands/sql) pattern. Supply a configured read-only connection named `sketchy_sandbox` with a small warehouse and statement timeout. **This step would use Snowflake compute.** It was not run in our tests.

```sh
snow sql --connection sketchy_sandbox --secondary-roles NONE \
  --enable-templating NONE --format CSV --silent \
  --filename "$work/check.sql" > "$work/result.csv" &&
  "$shadow" audit swapped < "$work/result.csv"
```

The decoder expects exactly the generated column names in order, one data row, a matching plan ID and unsigned decimal integer counts. It rejects files over 8 KiB, counts over 2⁵³ and discrepancies in profile totals. A client that inserts status lines, alters aliases or formats counts as decimals needs a reviewed CSV adapter. Retain the warehouse query ID, execution role, input object identities and actual bytes scanned. Treat summaries as sensitive.

## Adapt to four sealed relations

```sh
"$shadow" plan sealed.example.json
```

The [sample config](sealed.example.json) uses placeholders. Work on a separate copy. The four distinct relation names must use uppercase `DATABASE.SCHEMA.OBJECT` identifiers, each component beginning with a letter and containing at most 63 ASCII letters, digits or underscores. All four sources use numeric integer `WINDOW_ID` and `AMOUNT_CENTS`. Use one currency and amounts exactly representable in binary64. The candidate and ledger also need integer `ORDER_ID` with identical key semantics.

| Input | Scope and evidence |
|---|---|
| `history` | Two already approved windows, `tick - 2` and `tick - 1`. Their row counts must agree with `history_rows`, oldest first. |
| `published` | Version currently serving `tick`. Its count must agree with `published_rows`. |
| `candidate` | A dedicated private relation for the entire replacement partition, exactly one order per key. Any other tick or null tick is a violation. |
| `ledger` | Independently trusted orders and authoritative amounts for `tick`. One row per expected key. `expected_rows` comes from the independent source manifest. |

Set `tick` to a value of at least two. Fill out `revision` with the real scope, generation, sealed revision IDs and manifest digest. Keep `verified` false until the trusted producer has checked closure, immutable identities, scope, expected counts and comparable unmasked visibility for the audit role. Then generate a **fresh** plan with the final config, execute it in the sandbox, and pass the CSV to `audit` with that same config. An ID derived from configuration, policy and SQL detects accidental mix-ups. A copied ID cannot authenticate a result. A matching count alone cannot prove completeness.

The [reconciliation SQL](src/controls.sql) groups by key before the full outer join to avoid a duplicate-key cross product. A valid ledger must contain the expected number of rows and have no duplicate IDs, null IDs or null amounts. A missing row or an unexpected row relative to the draft is a disagreement when the ledger is valid. If ledger validity is unknown, the required reconciliation remains absent, causing a hold unless another check already rejects. Once the producer verifies the input versions, a duplicate or null draft key, out-of-scope row, null or invalid draft amount, draft row-count mismatch or confirmed disagreement rejects. A history or published count mismatch withholds evidence for that comparison. A role filtering both sides can hide changes. The demo deliberately derives both sides from constants. Use a genuinely independent ledger in real work.

The [example policy](src/policy.json) is intentionally narrow. It requires at least ten valid values for distribution evidence. A twelve-point cumulative share change requests review. A ten-point increase in the high tail or a replacement gap above 25 points can hold. These illustrative settings use two past windows with no seasonality. They need replay on a longer adjudicated history before any enforcement. Four profiles and a full reconciliation fit one statement, which can still involve several scans and costly joins.

## Verification and limits

```sh
cargo test --locked
cargo test --locked -- --ignored
cargo clippy --locked --all-targets -- -D warnings
```

The default tests include a Snowflake-dialect parser check for all four plans and a replay of the three mock CSVs. Two opt-in execution tests use a local DuckDB CLI on Unix. One verifies that the three self-contained queries return the committed fixtures. The other exercises the four-relation plan on temporary in-memory tables, including a good draft, duplicate keys, out-of-scope data, a one-cent error and a null amount. The sealed relation example needs local customer validation. A parser and a different SQL engine cannot validate Snowflake type semantics, CLI formatting, access, cost or execution. No account was contacted. See the [product analysis](../../research/snowflake-path.md) for next steps and [publication constraints](../../research/wap-warehouses.md) before considering a publisher.
