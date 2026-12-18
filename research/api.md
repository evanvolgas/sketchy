# Using Sketchy from an agent or a local job

The Rust binary exposes the same calculations through MCP over standard I/O, an HTTP JSON API and the CLI. All three use [one typed catalog and dispatcher](../src/operations.rs). The servers do not store profiles or accept database credentials, SQL execution requests or caller-supplied file paths. A process can opt into read-only access to a specific local SQLite journal. The job-side PostgreSQL collector and journal writer are CLI-only. The caller owns ingestion, window completeness and any resulting action.

Build from the project root with `cargo build --locked --release`. Use the resulting executable in one of the following ways.

## MCP

Configure a client to launch `sketchy mcp`. Replace the path with the absolute path to your executable. For a client that accepts a JSON server map, the entry looks like this.

```json
{
  "mcpServers": {
    "sketchy": {
      "command": "/absolute/path/to/target/release/sketchy",
      "args": ["mcp"]
    }
  }
}
```

Use `tools/list` for input schemas. Call a tool with the JSON argument object used by the corresponding HTTP endpoint below. For example, ask an agent to compare a completed retail window with its baseline, explain which bins changed, and report insufficient coverage before drawing any conclusions about harm.

The [official Rust SDK](https://github.com/modelcontextprotocol/rust-sdk) handles transport and protocol versions. Tests cover the [2025-11-25 lifecycle](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle) and [2026-07-28 stdio transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio). The server reserves stdout for JSON-RPC. Tool results include structured JSON and a text copy. Check `isError` before consuming `structuredContent`. Unknown tools and invalid cursors are JSON-RPC errors. Invalid tool arguments yield a tool error with a message, following the [MCP error model](https://modelcontextprotocol.io/specification/2026-07-28/server/tools#error-handling).

## HTTP

Run `target/release/sketchy serve 7070`. The API binds only to `127.0.0.1` and prints its address on stderr. Use port 0 for an automatically assigned port. Ctrl-C requests graceful shutdown.

```sh
curl --fail-with-body http://127.0.0.1:7070/health
curl --fail-with-body http://127.0.0.1:7070/v1/tools
curl --fail-with-body http://127.0.0.1:7070/v1/profile \
  --header 'Content-Type: application/json' --data-binary @- <<'JSON'
{
  "policy": {
    "series": "lines.price.v1",
    "layout": {"column": "price", "cuts": [0, 5, 100]},
    "train": 8, "min_rows": 200, "period": 7,
    "open_after": 2, "close_after": 2,
    "rules": [{"signal": "nulls", "threshold": 0.05, "action": "incident"}]
  },
  "tick": 0,
  "csv": "price,qty\n3,2\n0,8\n,1\nNaN,3\n100,1\n"
}
JSON
```

The response has bins `[0, 2, 0, 1]`, one null and one invalid value. The five rows are enough to describe a distribution. They are below this example's minimum support for training. The threshold here is illustrative.

`GET /health` reports process readiness and version. `GET /v1/tools` returns an object with a `tools` array including the input JSON Schemas. For each tool, send `POST /v1/{name}` with the arguments directly as a JSON object. Success returns the result directly. For offline use, supply the same object on stdin to `sketchy call NAME` and inspect schemas with `sketchy tools`.

| Name | Arguments | Result and interpretation |
|---|---|---|
| `dbt_review` | `policy`, `manifest`, `run_results`, `exit_code` | [Artifact review](../integrations/dbt/README.md) for small, approved PostgreSQL dbt Core builds. Prefer `dbt-check` locally to avoid sending private SQL. |
| `route_backtest` | Schedule, observations, candidates, labels, costs and budgets | [Costs, missed incidents, coverage and selection](attention.md). An incomplete review prevents selection. |
| `journal_history` | `name`, optional `after_tick`, `limit`, `all_ticks` | Only when [configured at startup](journal.md). Returns proposed transitions and current state. |
| `release_observation` | scheduled `dataset`, `scope`, `tick`, `receipt`, optional `visible`, `incident`, `impact_confirmed` | [Match the current head](journal.md#connect-a-real-release) and produce one routing observation. |
| `alert_preview` | `owner`, `dataset`, `last_good_tick`, `warn_after_ticks`, `page_after_ticks`, `observations` | [Dry-run timeline](alerts.md). One owner notice, page and resolution per episode at most by default. An independent [impact generation](impact.md) can cause an additional page. |
| `shape_check` | `threshold`, `min_rows`, `original`, optional `refined` | [Bounds on the full numeric distribution gap](resolution.md), with optional reconciliation of a finer recount. Each pair contains `reference` and `current` windows. |
| `audit` | `revision`, `contract`, `tick`, `expected_rows`, `checks`, `profiles` | [Single-scope WAP decision](wap.md) and evidence. |
| `audit_release` | `base_commit`, `candidate_commit`, `manifest`, `outputs`, `limits`, `checks` | One decision across all outputs and cross-table checks. |
| `recheck` | `audit`, `audit_id`, `current` | Recompute the result and check publisher-supplied identity. Always enforce eligibility again at commit. |
| `mix` | `reference`, `current`, `min_trials` | [Rate decomposition](mix.md) by group, composition, and unsupported contribution. |
| `joint` | `rows`, `columns`, `reference`, `current` | [Dependence change](joint.md) between fields from two complete paired count tables. |
| `gradual` | `policy`, `windows`, `signal`, `direction`, `allowance`, `threshold`, `lookback` | [Directional cumulative change](gradual.md) for supported consecutive measurements. |
| `describe` | `column`, inline `csv` | Numeric reference quantiles, invalid and null counts, suggested fixed layout and histogram. Nearest ranks use finite observations only. This operation sorts the sample in memory. |
| `profile` | `policy`, `tick`, inline `csv` with header | One [window](prototype.md). Submit only a complete file. Empty fields count as null. |
| `sql_plan` | `policy`, `tick`, `plan` | A `sql` string for one aggregate query. Review its scope and run it with a separate read-only job. |
| `sql_batch` | `policies`, `tick`, `plan`, optionally `row`, `complete` and original `plan_id` | One SQL statement with a plan ID, or a `windows` array if given the returned row. First count is the shared total, followed by nulls, invalids and bins for each policy in order. |
| `decode` | `policy`, `tick`, `plan`, `row`, `complete` | A window. Pass counts in query order including the independent total. Assert completeness only after confirming finality. |
| `compare` | `policy`, `reference`, `current` | Evidence for two complete compatible windows. A shift has no inherent severity. |
| `replay` | `policy`, `windows` in increasing tick order | A `decisions` array including training, gaps, evidence and incident transitions. Include the training history on every invocation. |
| `calibrate` | `candidates`, `windows`, inclusive incident `labels`, `costs`, `max_misses`, `max_false_opens` | Scores in input order and the selected zero-based index, or null when no candidate meets both budgets. Supply fully adjudicated history. Test the selection on separate data. |

For example, a plan can be `{"dialect":"postgres","relation":"invoices","tick_column":"window_id"}`. For the profile above the matching decode row is `[5,1,1,0,2,0,1]`. See the [query builder](../src/sql.rs) for type and dialect constraints. The [integration test](../tests/server.rs) walks from a SQL plan through decoding, comparison and replay to a calibrated decision on a synthetic null spike.

## Operational limits

- The [server](../src/server.rs) caps HTTP JSON bodies and MCP input lines at 2 MiB and checks serialized tool payloads against 4 MiB before adding protocol framing. See the [Axum body limit](https://docs.rs/axum/latest/axum/extract/struct.DefaultBodyLimit.html). MCP envelopes include a second text copy of results. Use CLI streaming replay for long histories. Splitting a history into independent replay calls resets training and incident state.
- Four calculations can run concurrently per server process. The server declines additional work while all slots are busy. An already running calculation can finish after cancellation. These are local resource limits, with no durable queue or distributed guarantees.
- HTTP tool errors return an `error` string. Common statuses include 400 for malformed JSON, 403 for rejected origin or host, 404 for unknown tool, 413 for an oversized body, 415 for the wrong content type, 422 for invalid arguments and 503 for saturation. Retry saturation with backoff. Keep the original history when retrying.
- Use a trusted machine. HTTP has no authentication or TLS. It rejects requests with an Origin header or a Host other than localhost or 127.0.0.1. Any local process can still call it. Keep the port private. The endpoint serves plain JSON. MCP clients launch a separate stdio process.
- Inline CSV can enter a model transcript. Prefer source-side aggregation for sensitive datasets. Even counts, labels and small groups may reveal information. Treat supplied text as data, review generated SQL and keep credentials outside the tools.
