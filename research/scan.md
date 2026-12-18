# The cost of computing a PostgreSQL profile

**The scan is real even when only counters come back.** On a warm local PostgreSQL table containing one million prices, the updated 128-bin query took 290.3 ms at the median. The previous plan took 4,236.0 ms. That is a 14.6× speedup for this specific query. A simple count took 105.3 ms. All three read every row.

## Median execution times

| Query | 100k current | 100k original | 1M current | 1M original | 1M original ÷ current |
|---|---:|---:|---:|---:|---:|
| Count only | 10.6 ms | — | 105.3 ms | — | — |
| 2 bins | 28.5 ms | — | 251.7 ms | — | — |
| 8 bins | 35.4 ms | — | 341.8 ms | — | — |
| 16 bins | 26.8 ms | 46.9 ms | 257.1 ms | 501.7 ms | 2.0× |
| 32 bins | 25.4 ms | 76.2 ms | 272.0 ms | 829.1 ms | 3.0× |
| 128 bins | 31.9 ms | 387.6 ms | 290.3 ms | 4,236.0 ms | 14.6× |

A dash means the plan was unchanged and measured once per round. For a million rows and 128 bins the seven timings ranged from 255.6 to 464.2 ms with grouping and from 3,687.5 to 4,653.8 ms with conditional counts. The current 32-bin query took 10.7× as long on ten times the rows. Treat the numbers as a local comparison under a specific load. Use the [Rust measurements](scale.md) for the cost of comparing summaries after collection.

## What changed

The original [16](results/scan-original-16.sql), [32](results/scan-original-32.sql) and [128](results/scan-original-128.sql) bin queries computed one conditional count per bin. The [updated planner](../src/sql.rs) assigns each row to one bucket with PostgreSQL's `width_bucket` and groups by that number. It computes the output columns from the much smaller grouped result. Nulls and nonfinite prices use their own buckets. Absent cells become zero. Both approaches summarize every qualifying row and preserve the same fixed boundaries. No sampling is involved.

This optimization applies to **one numeric PostgreSQL series with at least 16 bins**. Narrower plans, categories, batches with multiple policies and other dialects keep the conditional counts. Sixteen is an implementation choice. The experiment does not identify an optimal cutoff. The grouped result can contain as many rows as there are populated bins plus two special buckets. Its final pivot can still get expensive for very wide layouts.

## How the test worked

- Local Docker on an Apple M4 Pro ran PostgreSQL 17.12 for Linux arm64. The disposable container had 256 MiB of shared buffers and no external network. Parallel query and JIT were disabled. Other host activity was uncontrolled.
- One heap table contained one integer window ID and one double precision price. Every row matched the same window. Prices cycled through 0 to 1,019, null, NaN, positive infinity and negative infinity. Evenly spaced cuts from the interior of [0, 1024] placed many prices exactly on a boundary.
- The harness checked all profile counts against the generator. For 16, 32 and 128 bins it also compared the two SQL results on the full data, an empty selection, a sparse selection and an all-null selection. These cases are checks on the tested values. They cannot establish equivalence on every input or PostgreSQL version.
- After verification and warmup, each table size had seven rounds with rotating query order. Each timing was PostgreSQL's execution time from `EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON)`. The script required one sequential scan returning the specified row count and zero shared block reads. Connection setup, planning, result transfer, the Rust comparison and publication were outside the timer.

A small answer can require a large scan. Before scheduling checks, inspect real partition pruning, actual rows and bytes read, query concurrency, replica impact, and the time left for reconciliation and publication. Measure cold reads, skewed values and real layouts separately. These numbers describe one synthetic PostgreSQL workload. They give no warehouse cost estimate or service throughput guarantee.

## Reproduce

Run from the checkout root with Bash, jq, Docker and a Rust toolchain. The [benchmark script](results/scan.sh) uses the pinned PostgreSQL image and drops its temporary container on exit. The [raw output](results/scan.log) includes all measured executions.

```sh
cargo build --release --locked
bash research/results/scan.sh > /tmp/sketchy-scan.log
grep '^{' /tmp/sketchy-scan.log | jq -s '
  group_by(.rows,.method)[] |
  [.[0].rows, .[0].method, length, (map(.ms) | sort | .[3])]'
```
