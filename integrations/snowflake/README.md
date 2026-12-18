# Audit a Snowflake result offline

Two orders have each other’s prices. The price histogram still matches. A join to an independent ledger finds both errors.

This example generates a read-only SELECT and evaluates one CSV row of counts. You run the query yourself. Sketchy opens no warehouse connection, publishes nothing and sends no alerts.

## Replay three CSVs

From the repository root with Rust and jq, run the [synthetic fixtures](mock/swapped.csv) generated using DuckDB.

```sh
sf=integrations/snowflake
cargo build --locked --manifest-path "$sf/Cargo.toml"
shadow="$sf/target/debug/sketchy-snowflake-shadow"
for scenario in clean swapped unverified; do
  "$shadow" audit "$scenario" < "$sf/mock/$scenario.csv" |
    jq -c '.receipt | {verdict,violations}'
done
```

Expect a pass for ten matching orders, a reject for two ledger violations and a hold for unverified evidence. **Exit zero means the calculation finished.** Inspect `.receipt.verdict` even on success. All results are advisory.

To send the same input to the [root API](../../docs/api.md), use `request` instead of `audit`. It emits the argument object for MCP `audit`, HTTP `POST /v1/audit` or this local command.

```sh
cargo build --locked
"$shadow" request swapped < "$sf/mock/swapped.csv" | target/debug/sketchy call audit
```

## Optional sandbox query

Generate and review a self-contained SELECT with synthetic rows.

```sh
work=$(mktemp -d)
"$shadow" plan swapped > "$work/check.sql"
cat "$work/check.sql"
```

Running this next step **uses Snowflake compute**. Use an authorized read-only Snowflake CLI connection named `sketchy_sandbox`, a small warehouse and a statement timeout. Live Snowflake execution, formatting and cost remain unverified.

```sh
snow sql --connection sketchy_sandbox --secondary-roles NONE \
  --enable-templating NONE --format CSV --silent \
  --filename "$work/check.sql" > "$work/result.csv" &&
  "$shadow" audit swapped < "$work/result.csv"
```

Keep the exact uppercase headers in order, one row, matching plan ID and unsigned integer counts. The decoder rejects files over 8 KiB. Save the query ID, role and source versions privately. The plan ID catches mix-ups without authenticating results.

## Adapt the query

Copy [sealed.example.json](sealed.example.json). Name four distinct frozen relations using uppercase `DATABASE.SCHEMA.OBJECT`. Each needs integer `WINDOW_ID` and `AMOUNT_CENTS` in one currency. The draft and ledger also need integer `ORDER_ID`.

| Relation | Required contents |
|---|---|
| `history` | Two approved windows before `tick`, counts oldest first |
| `published` | The currently visible version of `tick` |
| `candidate` | Only the replacement window, one row per order |
| `ledger` | Independently verified keys and amounts for that window |

Keep `verified` false until the producer confirms closure, revision IDs, digest, expected counts and unmasked access. After approval, replace `swapped` in both `plan` and `audit` with the path to that same configuration file. Run the fresh query before auditing its CSV. The [example thresholds](src/policy.json) need calibration on longer history. A single query can still require multiple scans and a large join.
