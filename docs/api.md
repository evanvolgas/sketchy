# Using Sketchy from an agent or a local job

There are two ways to ask about a release. **Submit a request** when your job has just collected the measurements. **Read a fixed release** when an agent should explain a decision without supplying or changing the evidence.

Build with `cargo build --locked --release`. Run the commands from the repository root.

## Submit a request

Use the [same orders and payments example as the README](how-it-works.md). The entire body is the JSON object in [release.json](../examples/wap/release.json). The file name stays on your machine.

| Interface | How to run the audit |
|---|---|
| CLI | `target/release/sketchy call audit_release < examples/wap/release.json` |
| MCP | Call `audit_release` with the JSON object as its arguments |
| HTTP | POST the same object to `/v1/audit_release` as `application/json` |

Expect `verdict: reject`. Both tables pass individually. The release fails because payments reference three missing order IDs. A successful HTTP or MCP call means the operation ran. Always inspect the verdict.

For a single table use `audit` with [audit.json](../examples/wap/audit.json). This checks only orders. Expect `pass` with a price warning.

The CLI, MCP and HTTP share [one catalog](../src/operations.rs). The PostgreSQL collector, streaming snapshot reader and journal writer run only from the CLI. Neither server reads caller-supplied paths or executes SQL.

## Which operation should I call?

| Goal | Operation | Read first |
|---|---|---|
| Understand one configured release | `release_brief` with `{}` | `verdict`, `reasons`, `next_action` |
| Evaluate one draft or several related tables | `audit` or `audit_release` | `verdict`, `violations`, `holds` and any per-table warnings |
| Find a shift in a numeric column | `compare` with two profiles | `largest_change`, row counts and missing values |
| Learn when to investigate | `learn`, then `shadow` | `status` and `blockers` first, then the new decisions and checkpoint |
| Plan who to notify | `alert_preview` | `events` lists proposed actions |

## MCP

An MCP client can start Sketchy as a local process and call its tools over standard input and output. For a first session, let the agent explain just one release.

### Give an agent one job

For a client that accepts a JSON server map, replace both paths below with absolute paths on the machine that runs Sketchy.

```json
{
  "mcpServers": {
    "sketchy": {
      "command": "/absolute/path/to/target/release/sketchy",
      "args": ["mcp"],
      "env": {
        "SKETCHY_RELEASE": "/absolute/path/to/examples/wap/release.json",
        "SKETCHY_TOOLS": "release_brief"
      }
    }
  }
}
```

Ask your agent this question.

> Call `release_brief` with `{}`. Which rule stopped publication? Which warning can wait? What should I check next?

A useful answer would say that three distinct order IDs are missing, the price shift is only a warning, and you should check whether the order lookup covered all eligible orders before repairing the payments. The brief gives the number of missing IDs. It cannot tell you how many payments point to them. [Run the query](release.md#where-did-the-orphan-count-come-from) to find out.

`SKETCHY_RELEASE` points to a trusted release **request**. At startup the server evaluates it once and keeps a [compact read-only summary](release.md#let-an-agent-inspect-a-fixed-snapshot). Restart for a new draft. The file stays local. Reasons, identifiers and warnings can reach the client.

To use the general catalog instead, remove the entire `env` object. To restrict either server to selected tools, set `SKETCHY_TOOLS` to their comma-separated names. This limits discovery **and calls**. For a learning session try `learn,shadow,shadow_trial`. For a recovery review use `check_snapshots`. Empty, duplicate, unknown and unavailable names stop startup. Optional files for excluded tools stay unopened.

This applies to one server process. It leaves the standalone CLI unchanged. A client that can edit the environment or run commands independently can launch a different server. Keep file permissions and publisher controls separate.

### Discover tools

Use `tools/list` to discover input schemas. Try asking your agent to run `shape_check` with the contents of [shape.json](../examples/shape.json) and explain why an identical histogram could hide a change. Supply the JSON itself. The server cannot open the file.

The [Rust SDK](https://github.com/modelcontextprotocol/rust-sdk) handles the protocol. The server reserves stdout for JSON-RPC. Check `isError` before reading `structuredContent`. The text output repeats the result. Unknown tools and invalid cursors produce protocol errors. Invalid arguments produce [tool errors](https://modelcontextprotocol.io/specification/2026-07-28/server/tools#error-handling).

Use one newline-terminated JSON object per request. Malformed JSON, duplicate keys anywhere in a message and lines over 2 MiB including the newline close the MCP session. Treat a missing response as an incomplete check.

Use lossless integer decoding for counts and generations. Clients that represent all numbers as binary64 can round integers above 9,007,199,254,740,991. For large counts, use the original file in the trusted job and inspect the pinned brief.

## HTTP

Run `target/release/sketchy serve 7070`. The API binds only to `127.0.0.1` and prints its address on stderr. Use port 0 for an automatically assigned port. In a second terminal, try these requests with curl and jq.

```sh
set -o pipefail
curl -sS --fail-with-body http://127.0.0.1:7070/health | jq
curl -sS --fail-with-body http://127.0.0.1:7070/v1/tools | jq -r '.tools[].name'
curl -sS --fail-with-body http://127.0.0.1:7070/v1/audit_release \
  --header 'Content-Type: application/json' --data-binary @examples/wap/release.json |
  jq '{verdict, violations}'
curl -sS --fail-with-body http://127.0.0.1:7070/v1/profile \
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

The release response should say `reject` with three missing IDs. The separate price profile has bins `[0, 2, 0, 1]`, one null and one invalid value. The five rows are enough to describe a distribution. They are below this example's minimum support for training. The threshold here is illustrative.

`GET /health` reports process readiness and version. `GET /v1/tools` returns an object with a `tools` array including the input JSON Schemas. For each tool, send `POST /v1/{name}` with the arguments directly as a JSON object. Success returns the result directly. Inspect one schema locally with `target/release/sketchy tools NAME`.

## Tool reference

| Name | Arguments | Result and interpretation |
|---|---|---|
| `learn` | `series`, `layout`, `history`, optional signals, budgets and incident labels | [Learn thresholds](learning.md). Check `status`, `blockers` and `holdout`. Only `shadow` returns a policy and reference. |
| `shadow` | `policy`, `reference`, consecutive `windows`, optional `feedback` | Frozen predictions, optional reviewed batch scores and a `next_reference` checkpoint. |
| `shadow_trial` | `current` and `candidate` each with `policy` and `reference`, shared `windows` and `feedback` | [Compare frozen fits](learning.md#would-a-refit-hide-a-failure) on reviewed data. Reports changed detections, missed incidents grouped by cause, clean time, costs and both next references. |
| `sql_history` | `plan`, `series`, `layout`, `first`, `last`, optionally `plan_id`, `rows`, `complete` | [Grouped SQL or validated input for learning](#warehouse-history). |
| `dbt_review` | `policy`, `manifest`, `run_results`, `exit_code` | [Artifact review](../integrations/dbt/README.md) for small, approved PostgreSQL dbt Core builds. Prefer `dbt-check` locally to avoid sending private SQL. |
| `quiet_audit` | `series`, `policy_id`, `first_tick`, `outcomes`, `sample_size`, optional `draw`, `review`, `unscored_sample_size` | [Sample quiet decisions](diagnostics.md#how-many-problems-could-be-hiding-in-quiet-periods) or [audit the entire schedule](diagnostics.md#what-if-the-missing-scores-hide-more-failures) with separate samples of quiet and unscored ticks. |
| `route_backtest` | Schedule with optional `scope`, observations, candidates, labels, costs, budgets and optional `holdout` | [Test the routing winner on a later interval](../examples/README.md#would-the-winner-miss-a-shorter-incident). An incomplete review prevents selection. |
| `watch_history` | `name`, optional inclusive `first` and `last`, optional `incidents` and `compare_to` | [Stored shadow decisions](#shadow-history) and optional review across batches. Requires server configuration. |
| `journal_history` | `name`, optional `after_tick`, `limit`, `all_ticks` | Only when [configured at startup](#alert-journal). Returns proposed transitions and current state. |
| `release_observation` | scheduled `dataset`, `scope`, `tick`, single-output `receipt`, optional `approved_policy_digest`, `visible`, `monitor` or `incident`, `impact_confirmed`, `impact_generation` | [Match the current head](#alert-journal) and produce one routing observation. |
| `alert_preview` | `owner`, `dataset`, optional `scope`, `last_good_tick`, `warn_after_ticks`, `page_after_ticks`, `observations` | [Dry-run timeline](../examples/alerts.json). One owner notice, page and resolution per episode at most by default. An independent impact generation can cause an additional page. |
| `shape_check` | `threshold`, `min_rows`, `original`, optional `refined` | [Bounds on the full numeric distribution gap](../examples/shape.json), with optional reconciliation of a finer recount. Each pair contains `reference` and `current` windows. |
| `audit` | `revision`, `contract`, `tick`, `expected_rows`, `checks`, `profiles`, optional [partition counts](release.md#did-every-store-deliver) and [reconciliation](release.md#reconcile-by-key) | [Single-scope WAP decision](../examples/wap/audit.json) and evidence. |
| `check_snapshots` | Required `expected` contract and `source`, `replica`, `restore` receipts from `sketchy snapshot` | [Compare three exports](snapshots.md). Check `verdict`, `holds`, `violations` and whether an independent source digest was checked. For enforcement, [supply the publisher’s requirements separately](snapshots.md#keep-the-required-columns-under-publisher-control). |
| `audit_release` | `base_commit`, `candidate_commit`, `manifest`, `outputs`, `limits`, `checks`. Include `policy_generation` for verification. Optional `foreign_key` carries bound query evidence. | One decision across all outputs and cross-table checks. |
| `release_brief` | Optional `output`, `offset`, `limit`. Positive offsets require `receipt_digest` | [First blockers and counts](release.md). Only when configured at startup. CLI equivalent is `sketchy brief [QUERY.json] < release.json`. |
| `investigate_release` | `release`, original `receipt_digest`, `parents`, optional `references` | [Reproduce and challenge](release.md#is-the-check-independent) the multi-output decision. At most 128 declared nodes, 512 dependencies and 128 named comparisons. |
| `recheck_release` | `release`, `current` | Compare a replay against [publisher requirements and the retained receipt](release.md#could-someone-relax-the-rule). |
| `recheck` | `audit`, `audit_id`, `current` | [Recheck one draft](release.md#recheck-one-draft). Use `eligible` and enforce the conditions again at commit. Both verification tools report the original outcome as `audit_verdict` and the verification outcome as `verdict`. |
| `mix` | `reference`, `current`, `min_trials` | Rate decomposition by group, composition, and unsupported contribution. |
| `relationships` | `history`, `current`, optional `offset`, `limit`, [`mapping_directions`](diagnostics.md#which-column-is-the-key) | [Exact patterns in trusted rows](diagnostics.md#did-the-payment-methods-add-up), draft exceptions and unsupported counts. |
| `pca_fit` | `series`, `history`, optional `context`, `alpha`, `components` | [Frozen multivariate model](diagnostics.md#do-ordinary-numbers-look-unusual-together) and holdout results or blockers. |
| `pca_score` | `series`, `model`, `windows`, optional `compact` | Per-tick scores and contributions or a summary of consecutive reviews. No model updates. |
| `embedding_fit` | `space`, `vectors`, optional `projections`, `bins`, `seed`, `shard_id` | [Fixed layout and reference](diagnostics.md#did-embeddings-collapse). Use local JSONL for large or sensitive inputs. |
| `embedding_profile` | `layout`, `space`, either `vectors` with optional `shard_id` or `shards` with `disjoint:true` | Counts and direction summaries, with unique IDs required for merging. |
| `embedding_compare` | `layout`, `reference`, `current` | Check `direction_support`. Use `scores` and `context` to build matched panel observations. |
| `drift_panel` | `history`, `current` with tick, named scores and optional context, optional `alpha` | [One global advisory](diagnostics.md#how-many-measurements-should-trigger-one-review) for a fixed set of measures. Check `status` for abstention. |
| `joint` | `rows`, `columns`, `reference`, `current` | Dependence change between fields from two complete paired count tables. |
| `gradual` | `policy`, `windows`, `signal`, `direction`, `allowance`, `threshold`, `lookback` | Directional cumulative change for supported consecutive measurements. |
| `describe` | `column`, inline `csv` | Numeric reference quantiles, invalid and null counts, suggested fixed layout and histogram. Nearest ranks use finite observations only. This operation sorts the sample in memory. |
| `profile` | `policy`, `tick`, inline `csv` with header | One window. Submit only a complete file. Empty fields count as null. |
| `sql_plan` | `policy`, `tick`, `plan` | A `sql` string for one aggregate query. Review its scope and run it with a separate read-only job. |
| `sql_references` | `child`, `parent`, `keys`, `tick`, expected row counts, optional `binding`, `plan_id`, `row`, `complete` | [Count orphan keys and affected rows](release.md#where-did-the-orphan-count-come-from). Repeated child keys are allowed. |
| `sql_reconcile` | `candidate`, `reference`, `keys`, `fields`, `tick`, `expected_rows`, optionally `binding`, `plan_id`, `row`, `complete` | [Generate SQL or decode counts](release.md#reconcile-by-key) for keyed disagreements without returning raw records. |
| `sql_batch` | `policies`, `tick`, `plan`, optionally `row`, `complete` and original `plan_id` | One SQL statement with a plan ID, or a `windows` array if given the returned row. First count is the shared total, followed by nulls, invalids and bins for each policy in order. |
| `decode` | `policy`, `tick`, `plan`, `row`, `complete` | A window. Pass counts in query order including the independent total. Assert completeness only after confirming finality. |
| `compare` | `policy`, `reference`, `current` | Evidence for two complete compatible windows. A shift has no inherent severity. |
| `replay` | `policy`, `windows` in increasing tick order | A `decisions` array including training, gaps, evidence and incident transitions. Include the training history on every invocation. |
| `calibrate` | `candidates`, `windows`, inclusive incident `labels`, `costs`, `max_misses`, `max_false_opens` | Scores in input order and the selected zero-based index, or null when no candidate meets both budgets. Supply fully adjudicated history. Test the selection on separate data. |

For example, a plan can be `{"dialect":"postgres","relation":"invoices","tick_column":"window_id"}`. For the profile above the matching decode row is `[5,1,1,0,2,0,1]`. See the [query builder](../src/sql.rs) for type and dialect constraints. The [integration test](../tests/server.rs) walks from a SQL plan through decoding, comparison and replay to a calibrated decision on a synthetic null spike.

## Warehouse history

Generate one grouped query for 140 consecutive integer days. These two steps run locally from the repository root with jq. They require no warehouse credentials.

```sh
set -o pipefail
sk=./target/release/sketchy
sql_dir=$(mktemp -d "${TMPDIR:-/tmp}/sketchy.XXXXXXXX")
cat > "$sql_dir/request.json" <<'JSON'
{
  "plan": {"dialect":"postgres","relation":"orders","tick_column":"day"},
  "series":"orders.price","layout":{"column":"price","cuts":[10]},
  "first":0,"last":139
}
JSON
"$sk" call sql_history < "$sql_dir/request.json" > "$sql_dir/query.json"
jq -r .sql "$sql_dir/query.json"
```

In a job, run that SQL on a complete, read-only snapshot. Save the result as one JSON array of numeric rows in query order. Each row contains the day, total, nulls, invalid values and bin counts. For example, `[0,1200,0,0,720,480]` means 720 prices below 10 and 480 at or above it.

For this exercise, the first pipeline supplies the same row format from the synthetic demo. Replace just that pipeline with your query runner in production. Set `complete:true` only after the source confirms finality.

```sh
"$sk" demo learn --request |
  jq '[.history | to_entries[] | .key as $day | .value |
    [$day, ((.bins|add)+.nulls+.invalid), .nulls, .invalid] + .bins]' > "$sql_dir/rows.json"
jq --slurpfile q "$sql_dir/query.json" --slurpfile rows "$sql_dir/rows.json" '
  . + {plan_id:$q[0].plan_id, complete:true, rows:$rows[0]}
' "$sql_dir/request.json" | "$sk" call sql_history |
  "$sk" call learn | jq '{status, period, through_tick, evidence_limits, blockers}'
```

Expect a weekly pattern through day 139. The counts omit the demo’s incident labels, so the fit reports `unreviewed_history`. Missing days, inconsistent counts or a changed plan ID stop decoding. Never silently fill gaps with zeros. The ID identifies the query and settings. Keep separate evidence of which snapshot was read. Iceberg plans require a pinned `snapshot_id`.

## Shadow history

Follow the [watch example](learning.md#keep-the-checkpoint-between-jobs) to initialize the file and append windows from a trusted job. Set `SKETCHY_WATCH` to its absolute path before starting `sketchy mcp` or `sketchy serve`. This enables `watch_history` on MCP and `POST /v1/watch_history` on HTTP. The operation is read-only. A caller can read any named watch in that file. No caller can choose a path. Use separate files for separate trust boundaries.

Send `{"name":"orders.price"}` for the latest 30 recorded ticks. Add both endpoints to select up to 2,048 ticks. Include `incidents` only with explicit endpoints and fully reviewed history. Omitting the labels leaves out `review`. This option is independent of `SKETCHY_JOURNAL`.

## Alert journal

Preview the journal locally from the repository root. A second identical write returns six duplicates and no new events.

```sh
work=$(mktemp -d "${TMPDIR:-/tmp}/sketchy.XXXXXXXX")
db="$work/orders.db"
target/release/sketchy journal record "$db" orders.hourly < examples/alerts.json
target/release/sketchy journal record "$db" orders.hourly < examples/alerts.json
echo '{"name":"orders.hourly"}' | target/release/sketchy journal read "$db"
```

Set `SKETCHY_JOURNAL` to the absolute path of an existing journal when launching MCP or HTTP to enable read-only `journal_history`. The job owns the schedule and writes. Use a distinct schedule name per dataset, scope and policy. Provide one observation per scheduled close, including missing jobs. A conflicting retry fails. Follow `after_tick` while `more` is true.

### Does a passing check mean readers have new data?

This one-table draft passed. Its publisher has yet to confirm the change.

```sh
target/release/sketchy call audit < examples/wap/audit.json |
  jq '{dataset:"orders",scope:"day=2026-12-17",tick:42,receipt:.}' |
  target/release/sketchy call release_observation |
  jq -e 'select(.verdict=="pass" and .published==false) | {tick,verdict,published,reason}'
```

Expect `published: false`. Supply one receipt from `audit`, `gate` or `pg-audit`. A whole `audit_release` response has a different shape. Obtain `visible` from a fresh publisher read with the matching `identity`, `audit_id` and `generation` one above `base_generation`. Never construct it from the audit alone. See the [PostgreSQL observer](../integrations/pilot/visible.sql).

Use `release_observation` to match an audit with the publisher's current visible revision. Provide the expected dataset, scope and tick independently. Omit `visible` if the draft has not been published. Pin the independently approved policy with `approved_policy_digest`. Preserve the returned `release` object and pass the same top-level `scope` to the preview, backtest or journal. A scoped recovery needs a matching identity, advancing visible generation and explicit healthy monitor and reader checks. Use a fresh committed read from the publisher. A stale snapshot can look internally consistent. A checksum detects accidental changes only.

Pass the complete same-tick decision from `replay` or `shadow` as `monitor`. The first breach, an incomplete window or missing support cannot prove recovery. Alternatively provide an independently verified `incident` flag. Omit health flags if the answer is unknown. Unscoped raw observations use `caller_managed` mode and leave all identity and health checks to the caller. Under the default policy, a single confirmed healthy close clears the episode. Set `recovery_ticks` to require a longer streak. This can merge unrelated incidents.

Supply `impact_generation` only for independently confirmed reader harm with `impact_confirmed:true`. Repeat the same positive number for reports of the same incident and increase it for distinct new harm. A fresh number can trigger another page during the open episode. A job attempt ID would overcount incidents.

## Operational limits

- The [server](../src/server.rs) caps HTTP JSON bodies and MCP input lines at 2 MiB and checks serialized tool payloads against 4 MiB before adding protocol framing. See the [Axum body limit](https://docs.rs/axum/latest/axum/extract/struct.DefaultBodyLimit.html). MCP envelopes include a second text copy of results. Use CLI streaming replay for long histories. Splitting a history into independent replay calls resets training and incident state.
- Four calculations can run concurrently per server process. The server declines additional work while all slots are busy. An already running calculation can finish after cancellation. These are local resource limits, with no durable queue or distributed guarantees.
- HTTP tool errors return an `error` string. Common statuses include 400 for malformed JSON, 403 for rejected origin or host, 404 for unknown tool, 413 for an oversized body, 415 for the wrong content type, 422 for invalid arguments and 503 for saturation. Retry saturation with backoff. Keep the original history when retrying.
- Use a trusted machine. HTTP has no authentication or TLS. It rejects requests with an Origin header or a Host other than localhost or 127.0.0.1. Any local process can still call it. Keep the port private. The endpoint serves plain JSON. MCP clients launch a separate stdio process.
- Inline CSV can enter a model transcript. Prefer source-side aggregation for sensitive datasets. Even counts, labels and small groups may reveal information. Treat supplied text as data, review generated SQL and keep credentials outside the tools.
