# What an attention budget buys on synthetic data

**Keep notifications off for this workload.** None of the 27 candidates met the illustrative pooled budget of one miss and one false opening per month on the calibration seeds in any of four traffic scenarios. Each simulated month contained eight incidents. Increasing the cost of a miss helped recover some incidents but could consume a great deal of attention. The [experiment](../examples/stress.rs) ran on 2026-12-17. Its held-out results follow.

## What changed with the alarm policy

At 3,000 rows per hour under persistent traffic, all three opening policies happened to select the same ordinary thresholds under a 10× cost for misses. These were a 2.5 percentage point increase in nulls and a 12 point absolute shift in the high-price share. The common thresholds make this a direct comparison. Totals cover 32 held-out months with 256 faults.

| Opening policy | Misses | False openings | Monthly false openings at p90 | Active hours outside faults | Total hours to detection across hits | Hits passing paired audit |
|---|---:|---:|---:|---:|---:|---:|
| One breach | 53 | 239 | 9 | 906 | 8 | 199 |
| Two consecutive | 152 | 124 | 6 | 408 | 110 | 104 |
| Two or urgent | 97 | 123 | 6 | 465 | 51 | 159 |

An immediate override at 11 points for nulls or 24 points for shape recovered 55 additional hits compared with the two-window rule. The extra hits came from 32 large one-hour null failures and 23 large one-hour price errors. The override caught zero of the 64 weak one-hour failures under the paired audit. The small change in false openings (124 to 123) reflects the stateful counting of incidents. It is too small to infer an improvement in false alarm rates. All three policies showed the same **1,033 review windows**, so sending a notification for every threshold crossing would defeat the point of incident grouping.

The single-window policy received credit for 203 hits by time overlap. Requiring the expected signal at opening and an inactive clean control reduced that count to 199. It passed the stricter audit for just 7 of 32 weak one-hour price errors. Without any injected failures the same policy still opened 243 incidents in the paired control. At one hundred comparable monitors, that control rate would imply about 759 openings per month before cross-monitor grouping. This arithmetic assumes the same marginal workload for every monitor.

## How the cost assumption changes the result

Each entry shows **misses out of 256 / false openings over 32 months** for the policy chosen using the indicated cost of a miss relative to a false opening. The parenthetical number is the zero-based policy index in the program. The 10× and 50× selections often coincide because this is a finite grid.

| Rows per hour | Busy-state retention | 2× | 10× | 50× |
|---:|---:|---:|---:|---:|
| 300 | 0 | 139 / 0 (26) | 56 / 407 (4) | 56 / 407 (4) |
| 300 | 0.92 | 141 / 1 (26) | 93 / 126 (5) | 73 / 408 (4) |
| 3,000 | 0 | 133 / 0 (8) | 29 / 245 (1) | 29 / 245 (1) |
| 3,000 | 0.92 | 131 / 1 (8) | 53 / 239 (1) | 53 / 239 (1) |

With 300 rows and persistent traffic, the higher cost ratio bought 20 additional detections for 282 extra false openings. Specify an attention budget separately from the cost ratio. At 3,000 rows, changing only the busy-state retention raised misses from 29 to 53 at the same policy. A benchmark based on independent windows would hide this sensitivity.

**A blind spot survives unlimited sample size.** The executable also profiles 300 prices of 11 and 300 of 19. Both distributions fall entirely above the sole cut of 10. Their exact bin counts are identical and the reported shape gap is zero even though every price changed. Add a cut at a business boundary such as 15 or monitor a separate reconciliation quantity when that distinction matters.

For a real pipeline, test independently sourced indicators of planned redactions, promotions and missing inputs. Include impacted row or revenue estimates in reviews. The experiment deliberately makes benign and harmful changes look similar in one column. A static threshold cannot explain their cause. Recheck all candidate changes against independent time blocks containing real, adjudicated incidents and quiet periods. These synthetic months are too incident-rich to estimate precision for a normal production month.

## Experiment

Reproduce from the repository root with `cargo run --locked --release --example stress`. The [Rust experiment](../examples/stress.rs) generates data and labels without calling the detector, sends the summaries through [calibration](../src/calibration.rs), then repeats evaluation with held-out seeds. This is an intentionally stressful mix of events. Every rate, cost and budget below is a scenario assumption or a measurement of that scenario. None is a production accuracy estimate.

[Uber's D3 engineering post](https://www.uber.com/ci/en/blog/d3-an-automated-system-to-detect-data-drifts/) describes raising the threshold for alerting above its estimated bounds to protect precision. [Google's SRE Workbook](https://sre.google/workbook/alerting-on-slos/) highlights detection and reset times alongside precision and recall. Both motivate measuring what a stricter alarm policy misses and how long a person could be looking at a stale alarm. Neither source supplied the simulation parameters.

### Traffic and failures

Each replay warms up on eight clean days, then runs for 30 days of hourly windows. Every hour has either 300 or 3,000 rows, with two price bins split at 10 plus nulls. Daytime runs from 08:00 through 17:59. Null probability is 2% plus 3 percentage points by day and 2 more in the busy state. The share in the upper bin among valid prices starts at 15% plus 15 points by day and 9 more when busy. A fair coin selects the busy state. The second scenario retains the previous state with probability 0.92 and otherwise redraws the coin. This changes persistence while preserving the expected busy share.

Each 90-hour block includes both a benign event and a later harmful one. Benign events last one to three hours. A planned redaction increases null probability by 4.5 points or a promotion increases upper-bin probability by 10 points. Faults are independently defined by the generator. For each valid price, a broken join drops the value with probability 4% or 15%, or a unit conversion error maps the value into the upper bin with probability 12% or 36%. Each combination of mechanism, severity and duration (one or five hours) occurs once per month in shuffled order. Some affected prices already occupied the upper bin.

### Calibration and scoring

Within each of four traffic scenarios, seeds 0–7 select policies. Seeds 8–39 supply 32 fresh months with 256 incidents. Each seed has its own baseline. The same seeds recur across scenarios for comparison. A paired control keeps precisely the same draws, including the harmless excursions, and omits corruption. Only warmup hours lacked full support. Late arrivals and missing windows are outside this test.

The [monitor](../src/monitor.rs) pools each hour of day separately, freezes the reference and requires at least 100 rows. Both rules can open incidents. The 27 candidates cross three null-increase thresholds (2.5, 5 or 9 points), three absolute shape gaps (8, 12 or 20 points) and three opening policies. The opening policies require one breach, two consecutive breaches of the same rule, or two with an immediate override at 11 points for nulls or 24 points for shape. Recovery requires two hours below 80% of the triggering threshold. Candidate indexes use this order with shape varying fastest, then null threshold, then opening policy.

An incident earns at most one hit, from a fresh opening during the inclusive fault interval. A prior open incident cannot earn credit by remaining open. Extra openings cost attention. For a stricter audit, require that the intended signal was active at opening and the paired control remained inactive throughout the entire fault interval. This conservative comparison can discard a genuine detection coinciding with a separate alarm.

The selection cost is `misses × ratio + false openings + 0.1 × (hours to first hit + active hours outside faults)`. The latter includes recovery lag after real incidents. The experiment pools raw counters from all eight calibration runs before ranking. For a separate strict selection, both misses and false openings must average at most one each per 30 days on calibration. This is a pooled budget. It does not guarantee compliance in each month. The reported 90th percentile is the 29th sorted count over the 32 held-out months.
