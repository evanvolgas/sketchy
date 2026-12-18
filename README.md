<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/sketchy-dark.svg">
    <img src="assets/sketchy.svg" alt="Sketchy" width="360">
  </picture>
</h1>

<p align="center"><strong>Catch bad data before readers see it.</strong></p>

<p align="center">
  <a href="#try-it-locally">Quickstart</a> ·
  <a href="#connect-an-agent-or-a-job">MCP &amp; API</a> ·
  <a href="#what-works-today">Integrations</a> ·
  <a href="#where-this-is-going">Roadmap</a> ·
  <a href="research/README.md">Research</a>
</p>

Sketchy is a Rust library, CLI, MCP server and local HTTP API for data quality checks. It compares distributions, checks staged data against business rules and returns **pass**, **hold** or **reject** for a specific release. It also helps you decide when a failed check deserves someone's attention.

**Experimental.** Start in shadow mode alongside your existing release job. Record what Sketchy would have blocked and who it would have interrupted.

## A green build can still ship the wrong prices

Two prices get swapped after dbt finishes testing an orders table.

| Order | Payment ledger | Draft | Difference |
|---|---:|---:|---:|
| 1 | $1.00 | $2.00 | +$1.00 |
| 2 | $2.00 | $1.00 | −$1.00 |
| **Total** | **$3.00** | **$3.00** | **$0.00** |

The row count, total, every percentile and the entire price histogram are identical. A check against the ledger by order ID finds both mistakes. Sketchy rejects the draft. The publisher can keep the last good version visible while the team fixes the prices.

## Try it locally

From the repository root, build with current stable Rust and a C toolchain for SQLite and TLS. The first build needs registry access or cached dependencies.

```sh
cargo build --locked --release
target/release/sketchy demo
```

The demo replays recorded dbt evidence and reconstructs 1,000 synthetic order lines in memory. It needs no database, dbt installation or credentials. Expect a rejection after the swap and a pass after correction.

Now try the opposite case, where the distribution **does** change.

```sh
target/release/sketchy compare examples/price.json OnlineRetail.csv different.csv
```

The share of lines priced below £5 falls from **89.09% to 70.03%**. Is something broken? The first file covers one morning and the second spans more than a year. [The original retail analysis](research/legacy.md) explains why those populations deserve a closer look before anyone gets paged.

## How Sketchy measures drift

A profile counts rows in fixed price ranges or categories, plus missing and invalid values. For numeric data, Sketchy compares the share below each boundary and reports the largest gap. In the retail example that gap is **19.06 percentage points at £5**. A warehouse can compute these counts locally and return only the summary.

For recurring jobs, compare like periods, such as Monday sales with previous Mondays. A [monitor](research/prototype.md) can require repeated breaches for noisy signals and act immediately on a severe one. Separate tools help investigate [gradual changes](research/gradual.md), [shifts in the customer mix](research/mix.md) and [broken relationships between fields](research/joint.md).

## Where it fits in Write, Audit, Publish

1. **Write** a private draft. Your pipeline seals the exact revision it intends to release.
2. **Audit** that revision. Sketchy can check dbt artifacts, compare profiles with historical windows and reconcile individual amounts against a separate source.
3. **Publish** through your existing publisher. It must verify the revision, policy and approval again at commit time. Rebuilding the table after the check would produce unreviewed data.

| Decision | Example | What the job should do |
|---|---|---|
| **Pass** | A planned promotion changes prices and the approved ledger agrees. | Proceed to the publisher's final checks. |
| **Hold** | The ledger is still open or a required test never ran. | Keep the previous version visible. Collect fresh evidence and retry. |
| **Reject** | Two closed records disagree or a required key is duplicated. | Correct the draft or investigate the conflicting source. |

```sh
target/release/sketchy gate release < examples/wap/release.json
```

This example **intentionally exits nonzero**. Orders and payments each pass alone, but three payments have no matching order. Only a passing gate exits zero. A failed command or missing receipt must also stop publication.

For a working database example, [run the dbt and PostgreSQL pilot](integrations/pilot/README.md). The disposable test publisher keeps the old version visible through five blocked drafts and commits the correction once.

## When would I get paged?

A rejected draft and an outage have different consequences. A failed attempt can be corrected before the scheduled close while readers keep using good data.

```sh
target/release/sketchy call alert_preview < examples/alerts.json
target/release/sketchy call route_backtest < examples/attention.json
```

In the first example a late partition stays quiet. The owner gets a proposed notice at hour two, a page at hour four when the freshness deadline expires, and a resolution at hour six when readers can see a healthy release. Confirmed reader impact can escalate immediately.

The second example scores candidate policies against labeled incidents, including missed pages, delay and unnecessary interruptions. The [SQLite journal](research/journal.md) persists proposals and suppresses retries. **Sketchy sends no notifications.** Your scheduler must report missing jobs and your delivery system owns actual messages.

## Connect an agent or a job

Use the same JSON inputs for CLI `call`, MCP tool arguments and HTTP request bodies. Start with `target/release/sketchy tools --list` or inspect a schema with `target/release/sketchy tools audit`.

**MCP** · Configure a client that accepts a server map to launch the binary over stdio.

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

**HTTP** · Start `target/release/sketchy serve 7070` and run this in another terminal.

```sh
curl --fail-with-body http://127.0.0.1:7070/v1/audit \
  -H 'Content-Type: application/json' --data-binary @examples/wap/audit.json
```

HTTP success means the calculation ran. Inspect the verdict before acting. HTTP is unauthenticated and loopback-only. MCP and HTTP have no database execution or publication tools. Keep credentials in the trusted collection job and prefer aggregate profiles over raw records in agent transcripts. See the [API guide](research/api.md) for schemas, limits and opt-in journal access.

## What works today

| System | Current support |
|---|---|
| [dbt Core with PostgreSQL](integrations/dbt/README.md) | Review build artifacts against required tests and an independently captured invocation. Runs as a job step. |
| [PostgreSQL](integrations/pilot/README.md) | Read-only collector for one integer key, value and window ID. Draft limit of 100,000 rows. A [reference SQL publisher](integrations/postgres/README.md) demonstrates guarded commits. |
| [MySQL and Iceberg via Trino](research/sql.md) | Aggregate SQL generation and result decoding, tested against local databases. Bring your own query runner. |
| [Snowflake](integrations/snowflake/README.md) and [BigQuery](research/sql.md) | Offline-tested SQL plans. Snowflake also has a read-only query and CSV workflow. No live cloud validation yet. |
| [Streaming and Kafka](research/streaming.md) | Merge partition summaries and check offsets and watermarks. The [Kafka example](research/kafka.md) reads finite ranges. |

## What it can miss

- **Changes inside a bucket.** Counts at the configured boundaries are exact. Movement within a range can disappear. [Bound the uncertainty and try a finer cut](research/resolution.md).
- **Errors shared by both sources.** In a [retail replay](research/retail-pilot.md), an independent simulated ledger caught all 97 affected days with injected 100× price errors. When the ledger inherited the errors, 44 days passed. Production detection rates remain unknown.
- **A change in business context.** A promotion and a pricing bug can look alike. Sketchy measures changes against comparable history without assuming a normal distribution. It cannot infer business harm from shape alone or classify every unusual row.

Sketchy has no hosted dashboard, scheduler or production notification service. The Rust engine never publishes data. The SQL publisher is an integration example that needs its own operational review.

## Where this is going

These are proposed priorities. There are no committed release dates.

1. **Make a dbt pilot easy to adopt.** Package the post-build handoff, support more models and measures, and make required evidence easier to review in version control.
2. **Scale beyond the PostgreSQL pilot.** Bind audits to immutable partitions and manifests. Validate Snowflake on a real account, then extend live coverage to BigQuery and Iceberg snapshots.
3. **Learn from real incidents.** Compare shadow decisions with owner-reviewed failures, promotions and quiet days. Measure missed harm, time stale and review effort before enabling any delivery integration.
4. **Support continuous operation.** Add durable stream checkpoints, missing-job detection, and opt-in notification delivery with acknowledgements and retries.

The [product brief](research/product-brief.md) explains the tradeoffs behind a dbt job step, a PostgreSQL extension and a Snowflake Native App.

## Verify the implementation

```sh
cargo fmt --check
cargo test --locked --all-targets
cargo clippy --locked --all-targets -- -D warnings
```

[Timed trials](research/qualification.md) · [Concurrent reader tests](research/concurrency.md) · [Alert policy experiments](research/attention-study.md) · [Design notes](research/design.md) · [Original Python prototype](https://github.com/evanvolgas/sketchy/tree/7a297f6284cc7ad0139423ca84044441154c1221)
