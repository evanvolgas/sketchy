<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/sketchy-dark.svg">
    <img src="assets/sketchy.svg" alt="Sketchy" width="360">
  </picture>
</h1>

<p align="center"><strong>Catch bad data before readers see it.</strong></p>

<p align="center">
  <a href="https://raw.githubusercontent.com/evanvolgas/sketchy/main/assets/sketchy-demo.mp4">Watch the 63-second demo</a> ·
  <a href="#try-it">Quickstart</a> ·
  <a href="docs/learning.md">Learn thresholds</a> ·
  <a href="examples/README.md">Examples</a> ·
  <a href="docs/api.md">MCP &amp; API</a> ·
  <a href="docs/faq.md">FAQ</a>
</p>

Sketchy checks a draft table before your pipeline publishes it. It compares distributions with historical data, verifies business rules and returns **pass**, **hold** or **reject** with the evidence behind the decision. Run it as a Rust CLI, an MCP server or a local HTTP API.

**Experimental.** Start in shadow mode. Log what Sketchy would have blocked and who it would have interrupted. Your pipeline controls publication and alert delivery.

## Try it

The [video walkthrough](assets/sketchy-demo.mp4) shows how Sketchy catches two swapped prices, learns a weekly pattern and stops a release when the rules change. It uses synthetic data and on-screen captions.

From the repository root with stable Rust and a C toolchain, run the offline demo.

```sh
cargo build --locked --release
target/release/sketchy demo
```

Two orders swap prices after dbt passes. The row count, total and every percentile stay the same. Checking each order against an independent payment ledger catches both errors.

```text
REJECT — the ledger found 2 wrong amounts. Keep the previous release visible.
   Net change 0 cents · sum of absolute differences 200 cents.
PASS — after the correction, every amount reconciles.
```

The demo uses 1,000 synthetic rows and recorded dbt results. No credentials or database required. [Try the retail CSVs](examples/README.md#measure-price-drift) for the opposite case, where prices shift sharply and the data may still be correct.

## Let Sketchy choose thresholds

```sh
target/release/sketchy demo learn
```

Watch Sketchy find a weekly pattern in 140 days of orders, compare alert rules and test the winner on the last 35 days. It can decline to recommend a policy when it misses a known incident or creates too many interruptions. [Learn from CSV or warehouse counts and score the next window](docs/learning.md).

Run a [local watch](docs/learning.md#keep-the-checkpoint-between-jobs) to remember the last window across retries. Before replacing a policy, [compare both fits](docs/learning.md#would-a-refit-hide-a-failure) on the same reviewed data. You’ll see which failures each one missed and how much clean time stayed quiet. Shadow runs never page anyone or change a release. [Sample quiet windows](docs/diagnostics.md#how-many-problems-could-be-hiding-in-quiet-periods) to find errors that never triggered a review.

## Write, Audit, Publish

Write a private draft and seal its revision. Audit that revision with Sketchy. Keep the previous version visible until your publisher verifies the same draft, policy and base revision at commit time.

| Verdict | Example | Next step |
|---|---|---|
| **Pass** | Required checks pass, with an advisory price shift | Proceed to the publisher’s final checks |
| **Hold** | A required check is missing | Collect evidence and retry |
| **Reject** | Payments refer to three missing order IDs | Investigate and correct the draft |

To see why a two-table release is blocked, run `target/release/sketchy brief < examples/wap/release.json`. The first page separates three missing order IDs from an advisory price shift. [Inspect the evidence](docs/release.md) or give an agent read-only access to that snapshot over MCP.

With Bash, jq and sqlite3 installed, run `bash examples/wap/rehearse.sh`. It counts missing order IDs, checks a corrected draft and shows how a policy change invalidates a pass. [Follow the six decisions](docs/release.md#rehearse-a-correction).

Only a passing `sketchy gate` exits zero. Recheck [one draft](docs/release.md#recheck-one-draft) or [a release](docs/release.md#could-someone-relax-the-rule) against the publisher’s requirements. For MCP, HTTP and `sketchy call`, inspect the audit’s `verdict` and the recheck’s `eligible` flag. [Run all three cases](examples/README.md#try-all-three-verdicts).

A blocked draft can be fixed before readers are affected. [Preview alerts](examples/README.md#decide-when-to-interrupt-someone) to see when an owner notice, page or resolution would go out. Sketchy sends no messages.

## What can catch a silent error?

| Symptom | What to try |
|---|---|
| Sales move between stores and the total stays flat | [Check each store’s delivery](docs/release.md#did-every-store-deliver) against its own closeout |
| Totals look right but records have the wrong owners | [Reconcile by key](docs/release.md#reconcile-by-key) against a separate ledger |
| A replica and a restored backup agree but both missed a transfer | [Compare each copy to the source](docs/snapshots.md) at the same transaction boundary |
| One payment method disappeared from a subtotal | [Learn row relationships](docs/diagnostics.md#did-the-payment-methods-add-up) and inspect exceptions |
| Orders and units look normal separately but diverge | [Score them together with PCA](docs/diagnostics.md#do-ordinary-numbers-look-unusual-together) |
| An encoder repeats the same vector | [Compare embedding summaries](docs/diagnostics.md#did-embeddings-collapse) |

Learned relationships, PCA and embedding drift are investigation tools. Require explicit checks for facts that must hold.

## Connect a pipeline or agent

Run `target/release/sketchy mcp` over stdio or `target/release/sketchy serve 7070` on loopback. Both accept the same JSON inputs as the CLI. [Setup, schemas and limits](docs/api.md).

| System | What works today |
|---|---|
| [dbt Core](integrations/dbt/README.md) and [PostgreSQL](integrations/pilot/README.md) | Post-build checks, read-only audit of up to 100,000 draft rows and a [reference publisher](integrations/postgres/README.md) |
| MySQL and Iceberg via Trino | Generate aggregate SQL and decode results. Tested locally. Bring a query runner. |
| [Snowflake](integrations/snowflake/README.md) and BigQuery | Offline-tested SQL plans. Snowflake also supports CSV replay. Live cloud validation is pending. |
| [Streaming](examples/README.md#replay-a-stream) | Merge partition counts and [resume a local watch](docs/learning.md#resume-a-partitioned-stream) across restarts. The Kafka example reads finite ranges. |

## Roadmap

Next priorities are a packaged dbt job step, independently verified warehouse snapshots and live Snowflake and BigQuery validation. Longer term, we want to measure misses and interruptions on real incidents, integrate broker acknowledgements and add opt-in delivery with acknowledgements.

For development, run `cargo test --locked --all-targets` and `cargo clippy --locked --all-targets -- -D warnings`.
