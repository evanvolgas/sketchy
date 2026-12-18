# How long does a PostgreSQL audit take?

This is the baseline with separate history and range queries. The [paired study](paired.md) measures the change to grouped queries. The current collector also adds a breakdown of ledger disagreements.

At the [collector](../src/pg.rs) limit of 100,000 draft rows, a local `pg-audit` took **639 ms median with two history windows** and **1,447 ms with sixteen**. Each history window held another 100,000 rows. All 180 timed commands returned the expected pass receipt. This measures one serial, warm-cache audit of one integer field on a shared developer machine. It excludes dbt, sealing, publication and notification delivery.

## Results

All times are milliseconds per audit. Wall time starts immediately before launching a fresh release CLI and ends after exit and captured output. It includes startup, job parsing, TCP login, a read-only repeatable-read transaction, all checks and profiles, rollback, scoring and receipt generation. Each row has 20 trials after two warm-ups. Median averages the central pair. P95 is the 19th ordered observation and is sensitive to a few slow runs.

| Rows per window | History windows | Min | Median | P95 | Max | Mean wall | Mean SQL | Ledger + digest | History profiles | Range checks |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 2 | 42 | 78 | 196 | 213 | 91 | 8 | 4 | 1 | 1 |
| 1,000 | 8 | 78 | 125 | 315 | 355 | 157 | 15 | 4 | 5 | 1 |
| 1,000 | 16 | 106 | 154 | 420 | 421 | 207 | 22 | 4 | 9 | 3 |
| 10,000 | 2 | 100 | 119 | 141 | 148 | 124 | 60 | 37 | 11 | 3 |
| 10,000 | 8 | 169 | 207 | 253 | 266 | 213 | 100 | 38 | 42 | 12 |
| 10,000 | 16 | 257 | 323 | 440 | 455 | 335 | 155 | 38 | 84 | 22 |
| 100,000 | 2 | 580 | 639 | 755 | 803 | 658 | 580 | 396 | 98 | 31 |
| 100,000 | 8 | 938 | 1,041 | 1,414 | 1,487 | 1,097 | 941 | 382 | 400 | 102 |
| 100,000 | 16 | 1,406 | 1,447 | 1,607 | 1,651 | 1,471 | 1,317 | 362 | 723 | 177 |

Mean SQL sums server planning and execution time for the collector role from [pg_stat_statements](https://www.postgresql.org/docs/17/pgstatstatements.html), reset before each group and divided by 20. The last three columns give mean execution for selected statements. SQL also includes draft profiling, scope validation and transaction setup. Range checks cover the draft and all requested history. The gap between wall time and SQL includes process startup, connection setup, protocol, client work and scheduling. We did not isolate those costs.

## What gets expensive?

- **Short histories.** At 100,000 rows and two history windows the ledger and digest statement used 68% of mean SQL time. It groups each side by key, reconciles them with a full join and computes a SHA-256 digest of the ordered draft JSON. This exact check can catch changed values attached to the wrong orders even when the histogram stays identical.
- **Long histories.** At sixteen windows, historical profiles alone used 55% of SQL time. Each extra window adds two sequential statements, a range check and a profile. At 100,000 rows, moving from two to sixteen windows added 736 ms of mean SQL time. A useful next experiment would group requested ticks into one scan and count out-of-range inputs alongside bins. Verify unchanged receipts and refusal of missing or invalid windows before adopting it. Reuse a stored profile only when its immutable source revision and profile definition match.
- **Small jobs.** With 1,000 rows, SQL accounted for about 9–10% of mean wall time. Measure connection reuse and fewer round trips before optimizing histogram arithmetic. Host contention and Docker networking may affect these results.

To estimate which parts of the combined ledger and digest statement matter, the harness ran each part independently under the collector role with [EXPLAIN ANALYZE](https://www.postgresql.org/docs/17/sql-explain.html), buffers enabled and per-node timing disabled. The medians below use five trials per query after one warm-up. Separate plans and cache states make the two probes unsuitable for summing or subtracting from CLI time.

| Draft rows | Digest only (ms) | Ledger join only (ms) | Ordered JSON text (bytes) | Temporary writes per full audit (KiB) |
|---:|---:|---:|---:|---:|
| 1,000 | 4.09 | 1.89 | 39,813 | 0 |
| 10,000 | 25.27 | 14.26 | 408,094 | 0 |
| 100,000 | 237.69 | 203.07 | 4,180,895 | 6,512 |

All temporary block writes occurred in the combined statement. The two 100,000-row probes wrote 222 and 592 blocks respectively, at 8 KiB per block. These counts measure PostgreSQL temporary writes. Physical disk traffic depends on the OS cache. PostgreSQL's [work_mem](https://www.postgresql.org/docs/17/runtime-config-resource.html) applies per operation, and several operations can allocate memory simultaneously. The digest constructs a complete ordered JSON array in the database. Its measured UTF-8 length gives a sense of scale, while peak database and client memory remain unmeasured. Keep the draft limit and benchmark concurrent jobs with memory instrumentation before raising it.

## Repeat on the current collector

A separate run of the same nine cases and 180 measurements on the diagnostic build, without the optional ledger version check, gave these results at 100,000 rows per window. The [paired experiment](paired.md) uses alternating launches to isolate the earlier performance change. Times across separate runs can also reflect machine load.

| History windows | Median | P95 | Mean ledger and digest SQL | Mean history SQL |
|---:|---:|---:|---:|---:|
| 2 | 478 ms | 517 ms | 353 ms | 47 ms |
| 8 | 613 ms | 675 ms | 354 ms | 191 ms |
| 16 | 809 ms | 847 ms | 355 ms | 377 ms |

The current [summary](results/product/current-collector-summary.csv), [observations](results/product/current-collector.jsonl) and [build record](results/product/current-collector-env.txt) cover batched SQL. The range column is zero because the range checks run inside scope and history queries. The isolated join probe still measures the simpler baseline join. All 180 receipts matched the untimed control for their case.

## Reproduce

From the repository root with Rust, Docker, jq and OpenSSL installed, run

```sh
cargo build --locked --release
out=$(mktemp -d)/results
bash integrations/pilot/benchmark.sh "$out"
```

The [harness](../integrations/pilot/benchmark.sh) copies the binary, starts a pinned disposable PostgreSQL container on a random loopback port and removes it on exit. A separate non-admin login receives SELECT on three synthetic tables. The job uses the [orders policy](../integrations/pilot/orders.json) in append mode without dbt, with the training count and expected rows adjusted per case. Draft and ledger each contain one matching window of unique integer order IDs with 100 evenly repeated price levels. The history table always contains sixteen ordered windows indexed by window ID. Every table is vacuumed and analyzed before timing. The script verifies role, read-only mode, ledger counts, duplicate and mismatch counts, histogram totals, history length and zero shape gap in the control receipt. It compares each timed receipt byte for byte with that control after timing.

The December 17, 2026 run used macOS 27.0.1 on Apple M4 Pro, Docker PostgreSQL 17.12 with a two-CPU and 1 GiB limit, 256 MiB shared buffers, 4 MiB work memory, JIT and parallel query disabled, local TCP without TLS. All measured queries recorded zero shared block reads. The host was shared, and cases ran in increasing order. This run gives no cold-cache, remote, concurrent, skewed-data or failure-path latency estimate. It does not measure detection accuracy.

See the [binary hash and environment](results/product/collector-env.txt), [wall samples and server totals](results/product/collector.jsonl) and [summary CSV](results/product/collector-summary.csv).
