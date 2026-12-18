# How scale and approximation affect Sketchy

**The expensive step here was reading rows.** In one local run on an Apple M4 Pro, [Rust](../src/lib.rs) read a million rows of in-memory CSV and counted a single numeric column into 32 bins in 297 ms. Comparing two already-built profiles took about 0.61 microseconds. This measures three library calls in isolation. The production question is whether the source can collect the right evidence on time and within budget.

## What happens to a million prices?

A source assigns each valid price to a fixed interval, with extra counters for null and invalid values. For a cut at $5, a price exactly equal to $5 goes on the high side. With 32 bins the counters occupy 34 × 8 = **272 bytes per field per segment per window**, excluding the layout, identity, provenance, allocation and serialization. The [SQL transport](sql.md) also returns a row total as an accounting check. The counters occupy the same space for 10,000 rows and a million. One million distinct segments would still require a million such summaries.

Disjoint partitions with a common layout add together exactly within the [supported limits](../src/lib.rs). Replaying a partition twice would count it twice. Use the [stream adapter](streaming.md) with independent partition closure information. A fast sum cannot verify coverage.

### Which part is approximate?

Every visible row contributes. The histogram preserves the counts at the selected cuts exactly for the values after numeric conversion. It discards each price's location inside its interval. This path uses neither random sampling nor a randomized quantile estimator. The separate exploratory `describe` helper stores and sorts all finite values. Keep that step to bounded samples.

For valid prices, `compare` reports the largest absolute gap in the fraction below each cut. It is a **lower bound** on the largest empirical gap over all prices. If every item costs $2 in the reference and $4 today and the only cut is $5, the reported gap is zero while the actual gap at $3 is 100 percentage points. A business rule about prices below $3 needs a cut at $3. Swapping prices between products can defeat even a perfect price distribution. The [publication test](publication.md) catches that failure via independent reconciliation.

The [numeric resolution diagnostic](resolution.md) also reports `shape_upper_bound` and `refine_bin`. To understand the bound, imagine placing every current price in a bin at its low end and every reference price at its high end, then reversing the arrangement. These extremes bracket what could be hiding inside. If your review threshold lies between the measured gap and its upper bound, reprofile **both** sides with a finer layout around the flagged bin before treating the distribution as safe.

For example, identical histograms with 32 evenly populated bins can hide up to 3.125 percentage points of cumulative movement. If a single bin holds 80% of each sample, they can hide as much as 80 points. An owner who cares about two points should examine the occupied bin masses before trusting the layout. This uncertainty concerns the observed rows only. Missing data, sampling variability, baseline selection and relationship errors require other checks.

## Single-thread measurements

Median elapsed time per operation. Both inputs to merge and compare represent a million rows each.

| Numeric bins | Profile 1M rows | Merge two profiles | Compare two profiles | Raw counters per profile |
|---:|---:|---:|---:|---:|
| 8 | 199.55 ms | 60.9 ns | 150.9 ns | 80 B |
| 32 | 296.91 ms | 143.4 ns | 614.1 ns | 272 B |
| 128 | 347.25 ms | 416.4 ns | 2,876.8 ns | 1,040 B |
| 1,024 | 226.28 ms | 3,260.5 ns | 12,977.8 ns | 8,208 B |

Holding the layout fixed at 32 bins illustrates the effect of row count.

| Rows per input | Profile one CSV | Merge two profiles | Compare two profiles |
|---:|---:|---:|---:|
| 10,000 | 1.70 ms | 120.5 ns | 485.6 ns |
| 100,000 | 16.01 ms | 120.0 ns | 541.0 ns |
| 1,000,000 | 296.91 ms | 143.4 ns | 614.1 ns |

The host was busy. The million-row 32-bin profiling times ranged from 172 to 392 ms. Timing noise can easily reverse the apparent ordering of different layouts. The comparison includes the numeric upper bound.

Numeric CSV profiling scans the records once and binary-searches the cuts per valid row. The categorical CSV path linearly searches the configured levels. The merge and compare routines iterate over bins. SQL has a different cost model. The current [generator](../src/sql.rs) usually emits a conditional aggregate per bin. See [the PostgreSQL benchmark](scan.md) for the grouped optimization for a single numeric profile of at least 16 bins. Large dictionaries and wide batches can cost significant planning and execution time even with one scan. A 1,024-bin library measurement says nothing about whether a warehouse accepts that many expressions.

## Reproduction and limits

Run from the project root.

```sh
cargo run --release --locked --example scale
```

[Benchmark source](../examples/scale.rs) · [Recorded CSV output](results/scale.log)

The recorded run used macOS 27.0.1 on an Apple M4 Pro, Rust 1.100.1 for aarch64-apple-darwin, on December 17, 2026. It used a single application thread with the normal OS scheduler and other work running. No core was reserved. The CSV had an integer price drawn deterministically from a 20-bit range and an integer ID, with 1% null and 1% malformed prices. The second profile moves roughly one fifth of the lower half to the upper half, rounding down in each bin. Assertions outside the timing loop check profiling against integer division, each merged count, and the expected maximum cumulative gap.

The benchmark doubles the batch size until a warmup takes at least 20 ms. It times seven more batches at that size, passing inputs and outputs through `black_box`. Each sample is batch elapsed time divided by calls. Minimum, median and maximum are reported in nanoseconds per call. Throughput units are rows/s for profile and calls/s for merge or compare. Some batches showed substantial scheduling variation. These medians describe repeated use of the same in-memory inputs, including validation, allocation and disposal of results. CSV generation, storage I/O, query execution, network, policy replay, incident tracking, API serialization and publication are excluded.

Before rollout, measure the largest real partition, actual field and segment counts, source bytes read, queue time, reconciliation joins, p95 and p99 completion latency and impact on other jobs. Include late data, retries and concurrent backfills. Compare end-to-end elapsed time against the consumer's freshness deadline. The [sizing scenarios](architecture.md) are a starting point for that exercise.
