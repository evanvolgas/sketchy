# Did the failure rate rise inside groups, or did traffic shift?

A checkout error rate can **fall from 46% to 24% while every channel gets worse**. In the synthetic case below each channel worsens by 10 percentage points. A change in channel shares offsets that increase by 32 points. An aggregate-only monitor looking for a rise would miss the failure. Reversing the periods gives the other danger, an aggregate rise while every channel improves.

Run the [Rust implementation](../src/mix.rs) from the repository root, or pass the same object to the `mix` tool. The two groups are mutually exclusive. A trial is one attempted checkout and an event is a failed attempt.

```sh
cargo run --locked -- call mix <<'JSON'
{
  "min_trials": 10,
  "reference": {
    "complete": true, "events": 46, "trials": 100,
    "groups": [
      {"id":"a","events":1,"trials":10},
      {"id":"b","events":45,"trials":90}
    ]
  },
  "current": {
    "complete": true, "events": 24, "trials": 100,
    "groups": [
      {"id":"a","events":18,"trials":90},
      {"id":"b","events":6,"trials":10}
    ]
  }
}
JSON
```

| Group | Reference rate | Current rate | Reference → current share | Within contribution | Mix contribution |
|---|---:|---:|---:|---:|---:|
| a | 10% | 20% | 10% → 90% | +5 pp | −16 pp |
| b | 50% | 60% | 90% → 10% | +5 pp | −16 pp |
| Total | 46% | 24% | 100% → 100% | +10 pp | −32 pp |

The output reports proportions on a 0–1 scale and changes ending in `_pp` in percentage points. `reversal` is true only if every group's nonzero rate change is opposite in sign to the nonzero aggregate change, false when that condition fails and null when some groups cannot be compared. This is a descriptive sign check. Ten trials here make the arithmetic visible and give no assurance of precision.

## Applying the result

1. Verify both populations. Check that units, exclusions, cohort definitions, upstream joins, completeness and time windows match. Supply independently checked event and trial totals. The tool rejects inconsistent sums but cannot discover a missing partition if all totals came from the same partial data.
2. Review `reference_coverage` and `current_coverage`, the fractions of trials in well-supported groups. A large change in mix can itself indicate a missing feed. Check any new, lost or sparse groups, even when their combined `unresolved_pp` is near zero.
3. Inspect `groups`, ranked by their largest absolute contribution, breaking ties by ID. Start with within-group increases for a harmful event such as checkout failure. Inspect `absolute_within_pp` as well. For example, two equally sized groups moving by +10 and −10 points give zero net change and ten points of absolute within-group movement. The [tests](../tests/mix.rs) cover both reversals, cancellation, partial support, disjoint populations and conservation over 256 combinations of sizes and support limits.
4. Run this diagnostic routinely for consequential rates even when the global monitor is quiet. Keep independent contracts for critical small groups. Confirm any operational harm against a business outcome, release, coverage signal or reconciliation before notifying an owner. This operation neither pages nor attributes causation.

Pass one stable, exhaustive, disjoint partition per request. Use opaque IDs, fold sensitive keys at the source and include an explicit unknown group for missing segment IDs. Changing the partition can change the explanation. Avoid summing attributions across overlapping dimensions such as platform and country. Each may account for the same movement. Daily counts give equal weight per trial, so a large invoice or burst from a single customer can dominate a row-level rate. Choose invoice or customer as the unit upstream where appropriate.

## Applying the check to Sketchy's retail samples

The [two CSV files](https://github.com/evanvolgas/sketchy/tree/7a297f6284cc7ad0139423ca84044441154c1221) have [different sampling periods](legacy.md). Treat each file as a complete sample only, with one trial per line and an event when UnitPrice is below £5. The aggregate rate falls from 890/999 to 680/971, a change of −19.058 points. At an illustrative support floor of 20 trials per country in **each** file, only the UK qualifies. Its rate falls from 864/963 to 609/873. The within-UK contribution is −18.593 points, the centered UK mix contribution is −0.012 points and the other countries contribute −0.453 unresolved points. Coverage falls from 96.4% to 89.9%. The result rules out an explanation based solely on shifting country shares. It does not distinguish sampling changes inside the UK from a pricing problem.

Reproduce the inputs in DuckDB from the pinned repository directory. The row with the grouping flag set gives the overall totals. Production totals require an independent coverage check.

```sql
SELECT filename, grouping(Country) AS is_total, Country,
       count(*) FILTER (WHERE UnitPrice < 5) AS events, count(*) AS trials
FROM read_csv(['OnlineRetail.csv', 'different.csv'], union_by_name=true, filename=true)
GROUP BY GROUPING SETS ((filename, Country), (filename))
ORDER BY filename, trials DESC;
```

## Method and limitations

[LinkedIn's ThirdEye engineering report](https://www.linkedin.com/blog/engineering/analytics/analyzing-anomalies-with-thirdeye) describes drilling into dimensions behind anomalies. [Trace's mix-shift analysis](https://www.hellotrace.io/blog/automating-mix-shift-analysis) illustrates the practical difference between customer tenure mix and cohort behavior. [Max Halford's engineering example](https://maxhalford.github.io/blog/kpi-evolution-decomposition/) allocates a product change by stepping through two factors. That path assigns the interaction to one side. For a comparison tool we want swapping windows to negate every contribution.

The formula follows the symmetric Kitagawa decomposition, described in [section 3.3, equations 3.1 and 3.2](https://pure.rug.nl/ws/portalfiles/portal/10068132/c3.pdf#page=6) and [the DemogAnr manual](https://cran.r-project.org/web/packages/DemogAnr/refman/DemogAnr.html). The original 1955 journal text was inaccessible during this research. We used those open derivations. Sources checked December 17, 2026.

For group share `w`, group event rate `r` and overall rate `R`, use subscripts 0 and 1 for reference and current. Set `c = (R0 + R1)/2`. For every group meeting the minimum in both periods, compute the following quantities in proportions before multiplying by 100.

- Within contribution is `(w0 + w1)/2 × (r1 − r0)`.
- Mix contribution is `(w1 − w0) × ((r0 + r1)/2 − c)`.

Centering at `c` is our choice for group-level attribution. It avoids large opposing mix contributions when every group has the same rate. It leaves the total unchanged over a complete partition because changes in shares sum to zero. With incomplete support the split between mix and unresolved depends on this convention.

For a group absent in one window or below the support floor, leave both components null. Its unresolved contribution is `(events1 / total_trials1 − c × w1) − (events0 / total_trials0 − c × w0)`. An absent group's mass is zero, and its event rate is undefined. The observed side still counts. Expanding the supported terms gives exactly the same expression, so within plus mix plus unresolved equals the observed aggregate change up to rounding. If no group qualifies, within and mix are null, and all movement is unresolved.

Counts are whole numbers. Each complete window must contain 1–2,048 positive-trial groups with unique IDs up to 128 bytes and fewer than 2⁵³ trials in total. Omit absent groups. `min_trials` must be positive. The threshold is an explicit support policy, with no built-in uncertainty guarantee or multiple-testing correction. Searching many partitions after seeing a change increases the chances of finding an impressive-looking coincidence. Preselect consequential partitions and evaluate candidate routing rules on independent histories.
