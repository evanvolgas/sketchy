# How much change can the histogram hide?

**Moving 700 of 10,000 prices from $4.10 to $4.85 produced a measured change of zero across 100 bins.** The Rust comparator also reported that the true gap could be as high as 7.93 percentage points. It identified the $4 to $5 bin as the place to look. Splitting just that bin at $4.50 and recounting both windows found the full seven-point shift.

![Counts before and after adding a single cut](../assets/refinement.svg)

The [executable study](../examples/resolution.rs) uses the library's numeric `profile` and `compare`. An independent calculation sorts all values in both windows and walks the combined support, moving past equal values together. It provides a reference answer for the study. The [raw results](results/resolution.log) list both methods, the upper bound and the suggested bin.

## Reading the evidence

Consider a question such as “Did the fraction of prices below *some* threshold change by at least five percentage points?” The biggest such difference over all thresholds is the empirical cumulative distribution function (CDF) gap. The following quantities are fractions in the API and percentage points in these tables.

- `shape` measures the biggest absolute gap at the configured cuts. It gives a lower bound on the full gap, subject to ordinary floating-point rounding. `largest_change` reports a cut, both shares and the signed change.
- `shape_upper_bound` bounds what could be hiding anywhere between cuts, including both tails. A wide interval can occur even for identical inputs. The width measures information lost when collecting counts. It says nothing about the probability of a problem.
- `refine_bin` identifies a zero-based bin with the largest upper bound. Values equal to a cut enter the bin to its right. In the example, index 4 covers prices at least $4 and strictly below $5.

If the upper bound is below five points, the full empirical gap is below five. If the measured gap reaches five, there is a witness. In between, the histograms alone leave that question unresolved. Use exact integer comparisons for borderline contracts. The five-point criterion is illustrative. This study examines recorded values only, with no inference about future data or business impact.

| Synthetic case | Bins | Measured gap | Full gap | Upper bound | Five-point question |
|---|---:|---:|---:|---:|---|
| $1 spacing | 100 | 0.00 | 7.00 | 7.93 | Unresolved |
| Add only $4.50 | 101 | 7.00 | 7.00 | 7.47 | Yes |
| 50¢ spacing throughout | 200 | 7.00 | 7.00 | 7.47 | Yes |
| 10¢ spacing throughout | 1,000 | 7.00 | 7.00 | 7.10 | Yes |
| Just one cut at $4.50 | 2 | 7.00 | 7.00 | 95.81 | Yes |
| Identical windows, just $4.50 | 2 | 0.00 | 0.00 | 88.81 | Unresolved |
| Identical diffuse background, $1 spacing | 100 | 0.00 | 0.00 | 1.00 | No |

The 9,300 background prices are evenly spread, rounded down to cents, from zero to just under $100. The other 700 prices all move within the same dollar. The final control uses the background alone. The first and last bins extend beyond the generated range.

**Operating choice.** Count critical boundaries directly. If the broader distribution matters and the interval is ambiguous, consider a second query on both immutable snapshots. Recount both sides at the same new cut, preserve the original audit, and version any permanent change to the layout. For an unbounded bin, use a meaningful domain cut. Cap the query budget and retain an unresolved result when data or budget runs out. Keeping only the old counts makes retrospective subdivision impossible. The example performs the extra measurement locally. The API returns the hint. The monitor and release gate use configured evidence and do not automatically query, hold or page on this bound. Any adaptive refinement policy needs its own replay.

## Original retail files

Using all 999 original lines and 971 comparison lines, retaining the price precision in each file, gives the following results.

| Layout | Actual bins | Measured gap | Full gap | Upper bound |
|---|---:|---:|---:|---:|
| [Price policy](../examples/price.json) | 7 | 19.06 | 22.28 | 58.19 |
| Reference deciles | 10 | 19.74 | 22.28 | 29.25 |
| Reference percentiles | 32 | 20.61 | 22.28 | 22.38 |
| Reference every 0.2 percentile points | 51 | 20.61 | 22.28 | 22.38 |

Each alternative freezes the nearest-rank cuts from the first file and drops duplicate cuts. Repeated prices explain why requesting 100 bins produced only 32. The price policy measures the share below £5 exactly from counts. That cut misses part of the maximum over *all* prices. With a hypothetical 20-point criterion the seven-bin profile leaves the question unresolved, and 32 bins suffice. [The samples cover very different periods](legacy.md). These results measure compression error on this pair. They give no accuracy estimate for alerts.

## Why the bound works

For each ordered bin let `A0` and `A1` be the shares of valid reference values accumulated before and through that bin. Define `B0` and `B1` similarly for the new data. At a threshold in this bin, the two cumulative shares lie in those two intervals. Their absolute difference can be at most

```text
max(A1 − B0, B1 − A0).
```

Take the largest result over all bins, including the tails. This costs one pass over the counts and constant additional working space. The Rust implementation rounds outward for the upper bound. The test checks 58,564 pairs of nonempty multisets, allowing zero, one or two copies at five different values. It covers ties on the cuts, unequal sizes and both tails. The test also moves each value to opposite ends of its bin and checks that the worse of the two possible orderings attains the bound within rounding error. Categorical distances require a different analysis.

A [KLL sketch](https://datasketches.apache.org/docs/KLL/KLLSketch.html) would be worth testing for exploratory quantiles or rank queries chosen after collection, especially when replaying raw history is expensive. It brings probabilistic rank error on both sides of a comparison. [The statistical notes](statistics.md) discuss how to budget that error. This experiment uses exact bin counts throughout. No sketch of a single column can reveal which two items exchanged prices when the multiset stayed the same. [Independent reconciliation](publication.md) covers that case.

## Reproduce

Run from the Rust project root. Omit the path argument to run only synthetic cases.

```sh
legacy=$(mktemp -d)
git clone --quiet https://github.com/evanvolgas/sketchy.git "$legacy"
git -C "$legacy" checkout --quiet 7a297f6284cc7ad0139423ca84044441154c1221
cargo run --locked --example resolution -- "$legacy"
cargo test --locked --example resolution
```

## Check the resolution of a proposed rule

```sh
target/release/sketchy call shape_check < examples/shape.json
```

This [request](../examples/shape.json) uses cents and a 0.05 threshold. Its two pairs contain the original counts and the recount. The original result is `unresolved` with `inspect: [400,500]`. The second result is `at_or_above`. In a job, omit `refined` on the first call, then consider paying for a second query only if the first is unresolved. A null endpoint denotes an open tail. Results can also be `below` or `insufficient` when either side lacks the stated minimum number of valid values. Borderline floating-point differences can remain unresolved.

[The Rust operation](../src/shape.rs) checks that both refined histograms retain every original cut, recover every old count including nulls and invalids, and preserve ticks, column and series. Two different populations can still give the same counts. The collector must pin snapshots externally. The operation never executes an extra query, authorizes publication or changes an incident policy.

## From PostgreSQL rows to the second measurement

The [PostgreSQL integration test](../tests/sql.rs) generated two 10,000-row windows in a disposable PostgreSQL 17 instance and queried them with the actual Rust `sql_plan` implementation. It took the midpoint of the returned interval, added the cut to the plan and requested both histograms again. The two-stage result matched the supplied JSON example, including the seven-point gap. This verifies the SQL, count decoder and diagnostic together on this controlled fixture. A production runner must retain both versions long enough to do the recount.

```sh
cargo test --locked --test sql postgres_refinement -- --ignored
```
