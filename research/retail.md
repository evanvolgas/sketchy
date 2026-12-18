# Would a pricing fault stand out on a real sales day?

**A one-day error in a small set of invoices was easy to miss.** The policy selected on spring and summer data caught 51 of 97 one-day price conversion faults in a 2% invoice cohort on held-out dates. It caught 87 of 95 three-day faults at that exposure. A simple requirement for two consecutive breaches missed all 97 one-day cases. A detector can look quiet and still be costly.

## Results

The [executable experiment](../examples/retail.rs) printed the following split counts. The 4,740 lines on the two boundary dates were read and excluded.

| 2010–11 period | Scheduled days | Dates with records | Included lines |
|---|---:|---:|---:|
| Dec 2 – Mar 31, history | 120 | 94 | 138,975 |
| Apr 1 – Jul 31, calibration | 122 | 98 | 143,338 |
| Aug 1 – Dec 8, evaluation | 130 | 111 | 254,856 |

The selected rule watched the share of valid prices at or above £100. It opened an incident on a rise of 0.5 percentage points twice in succession, or one point immediately. The null-share rule used one point twice, or two points immediately. Calibration scores for this policy and a simple one-point tail rule were very close, 0.661 and 0.668. The gap provides little reason to expect the same ordering on future data.

Each fraction below counts new openings attributable to the injected change divided by eligible starts in the evaluation period. The original data produced zero openings and 19 unsupported days for this policy. Unsupported days are retained in the timeline.

| Intervention on invoice lines | One day | Three days | Median affected share of lines on eligible first days |
|---|---:|---:|---:|
| 100× price, 2% invoice assignment | 51/97 | 87/95 | 1.44% |
| 100× price, 10% invoice assignment | 111/111 | 109/109 | 8.93% |
| Null price, 10% invoice assignment | 111/111 | 109/109 | 8.93% |
| Authorized 20% discount, positive prices | 0/111 | 0/109 | 99.76% |

The 2% invoice assignment changed between 0.25% and 4.88% of lines at the 10th and 90th percentiles of affected dates. Days without a single changed line were ineligible for that intervention. The 87 detected three-day faults accumulated 50 calendar days of delay, or 0.57 days per detection. For that scenario, eight starts went undetected. The larger corruption scenarios all opened the same day. These outcomes depend on the chosen cohort and on a cut positioned to detect this particular upward price error.

### Cost of waiting for confirmation

The holdout comparisons below were fixed by the program before evaluation. All include the null rule. The last three use a 0.5 point tail threshold. Hybrid policies escalate immediately at double each threshold.

| Policy | Original openings, calibration | Original openings, evaluation | 2% price fault, one day | 2% price fault, three days | Discount openings, three days |
|---|---:|---:|---:|---:|---:|
| 10 point CDF gap, once | 9 | 13 | 1/97 | 3/95 | 30/109 |
| 10 point CDF gap, twice | 4 | 1 | 0/97 | 0/95 | 72/109 |
| 10 point CDF gap, hybrid | 4 | 1 | 1/97 | 3/95 | 86/109 |
| Tail, once | 4 | 0 | 70/97 | 92/95 | 0/109 |
| Tail, twice | 0 | 0 | 0/97 | 41/95 | 0/109 |
| Tail, hybrid, selected | 0 | 0 | 51/97 | 87/95 | 0/109 |

The one-breach tail rule missed fewer faults on held-out dates but exceeded the attention budget during calibration. We kept the original winner. Picking the holdout winner now would require a fresh validation period. A sensitive detector that stays active can also make a poor intervention appear quiet. The one-breach CDF rule spent 66 evaluation days in an incident, reducing its opportunities to open a new one. The corresponding two-breach rule spent nine days active.

**Recommendation.** Track a domain-specific risk separately from broad drift. Where even a few mispriced orders matter, reconcile the authoritative price or currency unit directly before fulfillment. A daily fraction cannot establish correctness at the order level. The discount test illustrates a second limitation. The very same inputs could have come from an unauthorized 20% markdown. Relabeling those 220 scenarios as harmful would produce 220 misses for the selected policy. An independent price or promotion record determines which interpretation is correct. Zero openings on unlabeled history cannot establish a production false-positive rate.

## Experiment

The [Rust replay](../examples/retail.rs) uses all 541,909 invoice lines from D. Chen's [Online Retail](https://doi.org/10.24432/C5BW33), UCI Machine Learning Repository, 2015, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). UCI describes [transactions at a single UK retailer](https://archive.ics.uci.edu/dataset/352/online+retail) between December 1, 2010 and December 9, 2011. The data has price observations in sterling and no incident labels. The injected changes, evaluation design and judgments about the harm of a change are ours. Source accessed December 17, 2026.

We kept cancellations, zeros and negative prices. Each invoice line contributes once. Local calendar dates use the workbook's timestamps as recorded. We excluded both boundary dates from scoring and reference fitting because they could be partial. We treat other dates with records as complete for this exercise. A date without rows is an unknown observation and breaks a run of consecutive breaches. This is a modeling assumption. A deployed collector needs a separate completeness check.

Daily profiles count prices below £0, then use lower-inclusive edges at £0, £1, £2, £5, £10, £25 and £100. The first eight dates per weekday with at least 200 valid prices form a frozen, row-weighted reference. There is no gap-filling. The program checks that training never occurs inside either scoring period. It carries the unmodified monitor state through both chronological boundaries.

### How we changed the data

[Auto-Validate by History, §5](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/06/Auto-Validate-by-History.pdf) uses column swaps and synthetic corruptions to test recall in the absence of enough labeled incidents. We use the same general idea with a paired control for each intervention.

Every intervention starts from a fresh replay of the unmodified history up to that date. For each calendar day that would actually have changed rows, we try a one-day pulse and a three-calendar-day episode separately, excluding intervals extending past the end of the split. We assign whole invoices to a fixed cohort using FNV-1a of the invoice identifier modulo 100. This preserves unequal invoice sizes. A 2% cohort can have a very different share of the day's lines.

* Multiply price by 100 for invoices landing in the first two buckets. This mimics a minor-unit conversion error.
* Repeat with the first ten buckets.
* Replace prices with nulls in those ten buckets.
* Apply an authorized 20% discount to all positive prices as a benign control, without currency rounding.

Detection requires an incident opening within the affected interval. If the unmodified monitor also opens anywhere in that interval, we withhold credit and keep the start in the denominator. An existing incident, low support, a late detection or a break in persistence can all lead to a miss. The resulting counts measure the incremental chance of a new interruption on these particular start dates. They do not measure the chance that an analyst already investigating another incident would notice the fault. Starts overlap and reuse invoices. Treat them as paired scenarios, never independent incident samples.

### Selecting a policy without tuning on the test period

We compared 24 policies on April 1 through July 31, 2011. Every policy includes an increase in the null proportion of at least one percentage point. The second incident rule measures either the largest absolute empirical CDF gap at the seven cuts (6, 10, 14, 18 percentage points), or the rise in the proportion of valid prices at least £100 (0.5, 1, 2, 4 points). Each configuration tries opening after one breach, after two consecutive breaches of the same rule, or after two with immediate escalation at twice the threshold. Active rules clear after two consecutive supported days below 80% of the trigger.

We reject configurations exceeding two openings per 100 calendar days on the original history. We charge each such opening one unit and each active day 0.1 units. This is attention cost, regardless of whether the original data had a real problem. We then assume one harmful failure per 100 days, equally likely across the six fault and duration combinations, and three authorized promotions, equally split between durations. A missed failure costs ten units, each detection day of delay 0.2, and each incremental promotion opening one. These assumptions illustrate a preference for recall. Actual incident frequency, exposure and costs require owner input. The sum is a ranking heuristic, since interventions can interact in deployment. This custom paired score avoids assigning a clean label to every unmodified tick as the supervised `calibrate` operation would require.

## Reproduce

From the project root with Rust, curl and unzip installed, run the following commands. The first invocation uses calibration only. The second repeats the same selection before printing the chronological holdout.

```sh
work=$(mktemp -d)
curl -fsSL 'https://archive.ics.uci.edu/static/public/352/online+retail.zip' -o "$work/retail.zip"
unzip -p "$work/retail.zip" 'Online Retail.xlsx' > "$work/retail.xlsx"
shasum -a 256 "$work/retail.zip" "$work/retail.xlsx"
cargo run --locked --release --example retail -- "$work/retail.xlsx"
cargo run --locked --release --example retail -- "$work/retail.xlsx" --holdout
```

The local SHA-256 digests were `f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b` for the ZIP and `43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d` for the workbook. Only aggregate results are included here.

## Calendar and follow-up

All 18 Saturdays and Monday August 29 had no recorded lines during the holdout. The Saturday slot never trained. Three-calendar-day scenarios can therefore contain only two observed days. We have no evidence about the expected operating schedule. See [product history](product.md) for the exploratory follow-up and [another year](replication.md) for the unsuccessful replication of its apparent advantage.
