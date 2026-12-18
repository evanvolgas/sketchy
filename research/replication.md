# Does the product-level feature travel to another year?

## Protocol fixed before inspecting the earlier data

On 2026-12-17 at 15:40 UTC we chose the following replication based on [the first product experiment](product.md), before inspecting results or invoice values from the earlier year. Use the 2009–10 sheet of [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), excluding every date from December 2010 onwards. This is an out-of-time replication on the same retailer, running forward within a previously unused earlier year. It cannot provide independent customer or future-year validation.

1. Freeze per-SKU lower medians from December 2, 2009 to March 31, 2010. Require ten positive historical prices. Count unmatched prices as unsupported for the relative comparison.
2. From April 1, 2010 fit the first 30 available days with at least 200 valid prices. Use a single slot. Evaluate August 1 through November 30, 2010.
3. Compare three predefined rules. The relative rule counts prices at least 20 times the prior SKU median and opens immediately for an increase of 0.2 percentage points. The comparable raw-price rule substitutes a £100 boundary on all prices and uses the same schedule and threshold. The original selected rule uses the £100 boundary, eight supported dates per weekday, 0.5 points twice or 1 point immediately. All close after two supported recoveries.
4. Use identical one-day whole-invoice 100× price failures in FNV-1a buckets 0–1, then disjoint bucket pairs through 10–11, on all exposed evaluation dates. Credit only a new incident absent from the paired original history. Report original openings, active days, coverage and the number of faults caught. A new failure during an ongoing incident is a miss by this definition. The same dates and controls recur across arms and cohorts. Do not pool these as independent trials.
5. Publish all three results without tuning on this data. Treat the feature as promising for this failure if it catches more primary-cohort one-day cases than the original selected rule at no more than two additional background openings during these four months. An additional comparison with the same persistence and threshold helps distinguish feature value from alert sensitivity. This is a research criterion, never a deployment threshold.

## Results

**The product feature failed the replication criterion.** It caught the same number of one-day failures as the original rule in the primary cohort, with seven more background openings. That changes our recommendation. Keep this feature available for investigation. For expensive price errors, reconcile unit and price against an independently versioned catalog or invoice source before publishing.

The [program](../examples/product.rs) counted 212,510 lines in the evaluation dates. Of those, 59,092 (27.8%) had no qualifying reference among the 2,340 product medians. Each method had 104 supported evaluation days out of 122 calendar days.

| Rule | Primary cohort | Other five cohorts, in order | Background openings | Active days |
|---|---:|---|---:|---:|
| Relative to product, 0.2 pp once | 49/87 | 49/85, 53/86, 44/79, 48/83, 52/93 | 7 | 35 |
| Raw £100 threshold, 0.2 pp once | 44/87 | 47/85, 53/86, 48/79, 51/83, 51/93 | 9 | 34 |
| Original £100 rule, 0.5 pp twice or 1 pp once | 49/87 | 53/85, 60/86, 47/79, 51/83, 55/93 | 0 | 0 |

“pp” means percentage points. The second row offers a more direct comparison than the third. Both use the same policy settings. Context helped on the primary cohort relative to the equal-threshold variant but gave mixed results elsewhere. The different denominators remain part of the feature choice. A long-running incident can hide additional faults from this opening-based measure. Background openings include all changes on unmodified history and may be justified. There are no adjudicated incidents in this dataset.

Reproduce with D. Chen, [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository, 2019. The [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) source was accessed December 17, 2026. The calculations and counterfactual changes are ours.

```sh
work=$(mktemp -d)
curl -fsSL 'https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip' -o "$work/earlier.zip"
unzip -p "$work/earlier.zip" online_retail_II.xlsx > "$work/earlier.xlsx"
shasum -a 256 "$work/earlier.zip" "$work/earlier.xlsx"
cargo run --locked --release --example product -- "$work/earlier.xlsx" --earlier
```

Recorded SHA-256 digests are `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb` for the archive and `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980` for the workbook.
