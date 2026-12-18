# PostgreSQL history batching, paired comparison

**Batching cut median audit time from 1,429 ms to 838 ms** with 100,000 draft rows, a matching ledger and sixteen history windows of 100,000 rows each. Across thirteen synthetic cases on warm PostgreSQL, the batched build finished sooner in 258 of 260 pairs in the repeat run. Every timed receipt matched byte for byte. The two builds predate ledger diagnostics and receipt v2. The measured change includes removing a redundant draft range check.

The [first collector benchmark](collector-benchmark.md) identified a cost that increased with history length. The original collector ran a range check and a profile for every historical window. The [batched collector](../src/pg.rs) groups up to sixteen requested windows per statement. It uses PostgreSQL [width_bucket](https://www.postgresql.org/docs/17/functions-math.html) with inclusive lower bounds, counts NULLs, flags values outside the exact integer range and checks each window against the manifest. The existing draft scope check covers the candidate range. Ledger reconciliation and the ordered SHA-256 digest remain in both builds.

## Timing

Each row has 20 pairs on the same tables. Times are milliseconds per complete CLI launch. The window count excludes the draft. The savings column takes the median of the 20 individual percentage reductions, each relative to the original time in that pair. The count shows how often batching finished sooner. P95 is observation 19 of 20 in ascending order.

| Data | Rows per window | Windows | Original median | Batched median | Original p95 | Batched p95 | Paired saving | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 1,000 | 2 | 44 | 37 | 53 | 49 | 16.1% | 19/20 |
| Uniform | 1,000 | 8 | 73 | 41 | 101 | 54 | 44.2% | 20/20 |
| Uniform | 1,000 | 16 | 97 | 39 | 133 | 45 | 58.1% | 20/20 |
| Uniform | 10,000 | 2 | 89 | 76 | 112 | 98 | 13.5% | 19/20 |
| Uniform | 10,000 | 8 | 148 | 94 | 237 | 110 | 35.3% | 20/20 |
| Uniform | 10,000 | 16 | 245 | 120 | 315 | 139 | 52.3% | 20/20 |
| Uniform | 100,000 | 2 | 558 | 495 | 582 | 523 | 11.3% | 20/20 |
| Uniform | 100,000 | 8 | 912 | 645 | 948 | 655 | 29.4% | 20/20 |
| Uniform | 100,000 | 16 | 1,429 | 838 | 1,737 | 951 | 41.2% | 20/20 |
| Dense shift | 10,000 | 8 | 181 | 109 | 215 | 125 | 41.2% | 20/20 |
| Ties | 10,000 | 8 | 188 | 113 | 210 | 123 | 40.4% | 20/20 |
| NULLs | 10,000 | 8 | 178 | 112 | 224 | 138 | 39.5% | 20/20 |
| Skew | 10,000 | 8 | 183 | 114 | 206 | 131 | 38.2% | 20/20 |

At 100,000 rows per window, the benefit grew with the amount of history. With two windows, four history statements became one and mean history execution fell from 106.0 to 51.5 ms. With sixteen windows, 32 statements became one and mean history execution fell from 902 to 386 ms. At sixteen windows, mean execution time for the combined ledger and digest statement barely changed, from 377 to 376 ms. Both builds wrote 6,512 KiB in PostgreSQL temporary blocks per audit at this size. Neither run measured peak memory.

The paired design helps account for slow periods on a shared host. It cannot guarantee tail latency. There are only twenty observations per build in each group.

## How sensitive are the results to machine load?

The [first run](results/product/paired-first-summary.csv) overlapped other Rust builds and PostgreSQL work. The host's one-minute load average exceeded 100 during part of the experiment. We kept the [first raw samples](results/product/paired-first.jsonl), [environment](results/product/paired-first-env.txt) and [edge checks](results/product/paired-first-edges.jsonl) separate. Batching finished sooner in 248 of 260 pairs. With 100,000 rows and sixteen windows, medians were 1,840 and 1,042 ms, a median paired saving of 45.0%. P95 rose from 115 to 124 ms in the 10,000-row two-window case despite a lower median.

We repeated every case against the same binaries and fresh tables, keeping other project builds idle. The table above uses the repeat. The harness recorded [host load averages](results/product/paired-load.txt) at the start of each timed group. The one-minute averages ranged from 13.00 to 23.84 on a machine with fourteen logical CPUs. P95 in the 10,000-row two-window case fell from 112 to 98 ms in this repeat. These runs show how much observed times varied, without isolating the effect of host load.

## Did the decisions change?

The harness checked the exit status and matched **1,040 timed receipts across two runs** against a control per case. This covers the audit ID, scores, evidence, checks, decision and warnings. The receipt hashes also matched between runs. The four additional cases each used 10,000 rows per window and eight historical windows. Draft and ledger values always agreed.

| Case | Historical data and draft | Expected outcome |
|---|---|---|
| Dense shift | Every price moved from 2,499 to 2,500 cents, crossing one cut | Pass with a shape warning. Review is advisory in the [orders contract](../integrations/pilot/orders.json). |
| Ties | Equal frequency at the ten cut values, unchanged | Pass. The first bin stayed empty and each remaining bin contained 1,000 draft rows. |
| NULLs | 5% became 10% NULL, with every remaining value at 500 cents | Reject. The candidate exceeded its zero-NULL limit. |
| Skew | The top bucket grew from 0.1% to 4%, with all other rows at 100 cents | Hold. The upper tail grew by 3.9 percentage points. |

Each run included nine [untimed boundary checks](results/product/paired-edges.jsonl). The two builds emitted byte-identical receipts for the 256-window limit, seventeen windows with fractional cuts and integer endpoints ±2⁵³, a declared empty window and a replacement with uneven sparse windows. The empty window led to a hold for insufficient evidence. The sparse test also left an out-of-range value in an unrequested tick. Both builds refused to emit a receipt for a value of ±(2⁵³ + 1) in a requested window, a missing window expected to contain 100 rows, a wrong history count or a wrong published count. Error wording can differ. These comparisons check equivalence on synthetic data. They do not estimate false positive or false negative rates.

## Conditions and limits

The [harness](../integrations/pilot/paired.sh) ran one fresh release process at a time. It warmed each build twice per case, then alternated which build launched first in each pair. A monotonic clock covers startup, job parsing, TCP authentication, a read-only repeatable-read transaction, all SQL, rollback, scoring and output capture. The harness compares each receipt byte for byte after stopping the clock. It reads and resets [pg_stat_statements](https://www.postgresql.org/docs/17/pgstatstatements.html) after each invocation. SQL time includes planning and execution for the collector role. History time includes execution of every statement reading the history table, including the original range checks.

The run used Apple M4 Pro, macOS 27.0.1, a loopback-only Docker PostgreSQL 17.12 instance capped at two CPUs and 1 GiB, 256 MiB shared buffers, 4 MiB work memory, JIT and parallel queries disabled, and a separate read-only login without TLS. History was physically ordered and indexed by tick. The uniform fixture has 100 equally frequent prices and sixteen stored history windows in every case. Both runs recorded zero shared block reads for the timed SQL. The shared host had other work and cases ran in fixed order. Compare the paired builds within this run. A separate run at another time can have a different baseline.

This benchmark excludes remote connections, cold starts of PostgreSQL, simultaneous audits, dbt, sealing and publication. Grouping more rows per statement can change query plans and approach the statement timeout on larger or slower sources. Benchmark with production-like indexing, row widths, concurrency and memory limits before increasing the 100,000-row draft cap.

## Reproduce

The [environment record](results/product/paired-env.txt) identifies the two frozen releases used on December 17, 2026. The [raw pairs](results/product/paired.jsonl) contain ordered wall times and server metrics. The [CSV](results/product/paired-summary.csv) also includes min, max, means, temporary writes and statement counts.

To compare builds from the current checkout, run these commands from the repository root with Docker, Rust, jq, OpenSSL and patch available. The commands reverse the [collector change](results/product/paired-collector.patch) in a temporary copy. First reverse the [subsequent ledger changes](results/product/ledger-details.patch) to reproduce the collector source used for the measurements. Binary hashes can still differ across toolchains and later source revisions.

```sh
set -eu
work=$(mktemp -d)
cp Cargo.toml Cargo.lock "$work/"
cp -R src "$work/"
ln -s "$PWD/examples" "$work/examples"
ln -s "$PWD/integrations" "$work/integrations"
patch -d "$work" -R -p0 < research/results/product/ledger-details.patch
cargo build --locked --release --manifest-path "$work/Cargo.toml" --target-dir "$work/target"
cp "$work/target/release/sketchy" "$work/batched"
patch -d "$work" -R -p1 < research/results/product/paired-collector.patch
cargo build --locked --release --manifest-path "$work/Cargo.toml" --target-dir "$work/target"
bash integrations/pilot/paired.sh "$work/target/release/sketchy" "$work/batched" "$work/results"
```
