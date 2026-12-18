# When should a distribution change interrupt someone?

**Recommendation.** Show the measured difference for every comparable window. Learn how surprising it is from earlier comparable windows. Require a reason that the difference hurts someone before paging. Start with exact counts on frozen bins, a seasonal reference, replay and an owner review queue. Reserve formal statistical claims for monitors with explicit sampling assumptions. The policies below are design proposals. All examples are calculations or counterexamples, never production performance estimates. Sources checked 2026-12-17.

## A real false-alarm mechanism in Sketchy

At [7a297f6, main.py lines 24–46](https://github.com/evanvolgas/sketchy/blob/7a297f6284cc7ad0139423ca84044441154c1221/main.py#L24-L46), the demo keeps countries present in both files and repeats invoice totals once per line. Its [count and median checks](https://github.com/evanvolgas/sketchy/blob/7a297f6284cc7ad0139423ca84044441154c1221/sketchy.py#L215-L249) are then applied to this altered population. Recomputing from the committed CSVs gives the following results.

| Quantity | OnlineRetail.csv | different.csv |
|---|---:|---:|
| All lines | 999 | 971 |
| Lines in countries present in both files | 999 | 898 |
| Distinct invoice IDs after filtering | 66 | 819 |
| Single-line invoices after filtering | 12 | 755 |
| Median observed invoice total weighted by lines | 354.23 | 14.21 |
| Median observed invoice total weighted by invoices | 278.04 | 13.95 |

The count change goes from −2.80% to −10.11% solely by changing the population. That crosses the original 10% threshold. The [legacy analysis](legacy.md) also shows that these files cover very different spans of time. The files do not establish whether invoices are complete, whether the two sampling policies match or whether anything was harmful.

Reproduce with Python 3 from [the pinned checkout](https://github.com/evanvolgas/sketchy/tree/7a297f6284cc7ad0139423ca84044441154c1221). Only the ASCII fields used in the calculations matter here.

```python
import csv
from collections import Counter
from decimal import Decimal
from statistics import median

def read(name):
    with open(name, encoding="latin1", newline="") as f:
        return list(csv.DictReader(f))

a, b = map(read, ["OnlineRetail.csv", "different.csv"])
common = {r["Country"] for r in a} & {r["Country"] for r in b}
for data in [a, b]:
    rows = [r for r in data if r["Country"] in common]
    counts = Counter(r["InvoiceNo"] for r in rows)
    value = Counter()
    for r in rows:
        value[r["InvoiceNo"]] += Decimal(r["Quantity"]) * Decimal(r["UnitPrice"])
    print(len(data), len(rows), len(counts), sum(n == 1 for n in counts.values()),
          round(median(value[r["InvoiceNo"]] for r in rows), 2),
          round(median(value.values()), 2))
```

**Implementation consequence.** Persist grain, filter, sampling scheme, timezone, period, units, dictionary, bins, schema version, visibility scope and completion evidence with every profile. Count all rows before grouping. Keep added and lost groups observable. Compare invoice totals only after defining invoice completion. One hundred lines from one invoice may give just one independent observation of invoice value.

## What the monitor can establish

| Question | Evidence to present | Counterexample |
|---|---|---|
| Does the shape resemble a Gaussian? | Optional normal Q–Q plot for suitable numeric variables, with discretization and tail caveats. Show an empirical histogram regardless. | A stable bimodal price catalog can be correct. A Gaussian shifted by 100 can remain Gaussian. |
| Did the distribution change? | Compare like windows and show signed differences at named cuts, categories and tails. | Two prices move from 11 and 12 to 18 and 19 inside one bin. All bin counts stay equal. |
| Was the change unusual? | Show where this effect falls among past out-of-sample effects for similar exposures. | Weekly payroll or weekend traffic may be predictable. |
| Did something break? | Owner-approved contract violation, downstream failure, known unit mismatch, or a measured loss with an intervention. | The same jump in zero prices could be a deliberate giveaway or a broken decimal parser. |

[NIST’s normal probability plot](https://www.itl.nist.gov/div898/handbook/eda/section3/normprpl.htm) describes a shape diagnostic. [Rabanser et al.](https://papers.nips.cc/paper_files/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html) investigate detecting and characterizing shift. [Podkopaev and Ramdas](https://arxiv.org/abs/2110.06177) monitor a risk function to distinguish harmful changes in model performance. For general data pipelines, explicit constraints and downstream impact play the role of that risk measure. See the precedents in [Deequ](https://www.amazon.science/publications/automating-large-scale-data-quality-verification) and [TensorFlow Data Validation](https://github.com/tensorflow/data-validation/blob/master/docs/anomalies.md).

A **harm proxy** needs a named consumer, target, direction, tolerance, owner, action and freshness. Example policy for discussion only — an increase in the share of invoices missing a tax region merits review, a confirmed breach of the export job's maximum missing rate plus a rejected export merits action. A large change in region mix with no such evidence stays visible as a shift. If outcomes arrive late, track pending adjudication. If labels never arrive, report exposure and review burden and leave harm precision unknown.

## Compact effects for a first release

Use mutually exclusive categories and exact integer counts per finalized window. Explicitly count nulls, parse failures, NaNs and infinities with a defined precedence. Check that the counts plus usable values reconcile with the input. Publish denominators. A missing partition has unknown contents. A verified empty partition has zero rows and undefined conditional rates.

| Signal | Effect and explanation | Main guard |
|---|---|---|
| Volume and freshness | Count per expected interval or known exposure, absolute deficit, last completed event time vs deadline | Define expected empty windows, late arrivals and timezone changes. Never invent a percentage from a zero reference. |
| Nulls, errors, business tails | Current rate minus reference rate in percentage points, numerator and denominator on both sides | Record a direct count at each critical boundary. A small absolute drift can violate a hard constraint. |
| Ordered values | Maximum absolute cumulative share difference at frozen cuts, plus its sign and cut value | Use the [prototype](prototype.md) convention `x < c`. Include overflow. Report as a lower bound on the full empirical supremum. |
| Categorical mix | Total variation `TV = 0.5 × sum_j abs(p_j - q_j)`, plus largest positive and negative share changes | Freeze a dictionary, include OTHER and track new or missing required categories independently. TV cannot see churn wholly inside OTHER. |
| Interactions | Predeclare small, important joint histograms, ratios or conditional rates | Cap the slice set. Marginal checks miss a swap from equal shares of (0,0),(1,1) to equal shares of (0,1),(1,0). |

Estimate each distribution on its defined usable population. A null spike and a stable non-null histogram are compatible. A change in the global rate can come from changing group weights alone. With common groups and positive denominators, decompose it exactly as `sum((w_new − w_old) × rate_old) + sum(w_new × (rate_new − rate_old))`. Report entries and exits separately when a group is absent. If a group first appears, its previous conditional rate is undefined.

**Sketch error.** For rank estimates with simultaneous absolute error bounds `e_ref` and `e_now`, subtract both from the measured maximum cumulative gap and clamp at zero for a conservative lower bound on the empirical gap. Include both failure probabilities in the error budget. A guarantee at one preselected cut may fail to cover the maximum over many cuts. [Apache DataSketches](https://datasketches.apache.org/docs/KLL/KLLAccuracyAndSize.html) lists approximate single-sided rank error 1.33% at K=200 for the implementations shown. Two such errors sum to 2.66 percentage points. This is illustrative, with no implied guarantee for another Rust implementation, vendor sketch, confidence level, or numeric quantile value. Count exact boundary crossings for small tolerances.

## Why a single TV threshold will generate noise

An unchanged distribution with many categories can produce a dramatic empirical TV. Draw two independent samples of size n from the same uniform distribution on K categories. A given category has independent counts X and Y distributed as Binomial(n, 1/K). For each integer threshold i, the probability that exactly one count exceeds i is `2 F(i) (1 − F(i))`, with F the binomial CDF. Summing over i from 0 to n−1 gives the expected absolute count difference. By linearity, **expected empirical TV is (K/n) times the sum of F(i)(1 − F(i))**. The derivation does not assume independence across categories.

| n on each side | K=2 | K=10 | K=50 | K=200 |
|---:|---:|---:|---:|---:|
| 20 | 0.125 | 0.367 | 0.715 | 0.909 |
| 200 | 0.040 | 0.119 | 0.275 | 0.523 |
| 2,000 | 0.013 | 0.038 | 0.088 | 0.177 |
| 20,000 | 0.004 | 0.012 | 0.028 | 0.056 |

At n=K=200, the expected TV is 0.522698. Changing any single draw changes TV by at most 1/n. Applying [bounded differences, Theorem 9.1.3](https://ocw.mit.edu/courses/18-226-probabilistic-methods-in-combinatorics-fall-2022/mit18_226_f22_lec18-23.pdf) to the 2n draws gives `Pr(TV <= 0.20) <= exp(−n × (0.522698 − 0.20)^2)`, approximately 9.02 × 10⁻¹⁰. **A 0.20 threshold would fire almost every time on unchanged data in this example.** This is a constructed null model. For broader theory on estimating this distance, see [Jiao, Han and Weissman](https://arxiv.org/pdf/1705.00807).

Reproduce the table with NumPy and SciPy (checked with 1.26.4 and 1.13.1).

```python
import numpy as np
from scipy.stats import binom
for n in [20, 200, 2000, 20000]:
    for k in [2, 10, 50, 200]:
        f = binom.cdf(np.arange(n), n, 1/k)
        print(n, k, round(k/n * (f * (1-f)).sum(), 6))
```

**Consequence.** Condition calibration on dictionary, historical mix, current usable count and reference exposure. Merge rare categories using rules learned before evaluation. If evidence is sparse, lengthen the window or show an uncalibrated observation. Monitor a handful of mandatory categories with direct rules even when the overall distribution is sparse.

## A concrete empirical policy to test

The [local prototype](prototype.md) freezes the initial pooled reference and uses configured thresholds. The proposals here extend it with adaptive references, empirical calibration, operational policy and outcome tracking. Select settings on development replay, then lock them for a final holdout. No assumed false-alarm rate attaches to these numbers.

1. **Finalize.** Use disjoint event-time windows. Wait for the source’s completion policy, including the allowed lateness and expected partitions. Treat provisional, stale, incompatible, incomplete or replayed input as ineligible for new drift decisions. Alert separately on overdue coverage with a specific owner. A new revision replaces its window, with downstream recomputation and an audit trail. [Beam’s guide](https://beam.apache.org/documentation/programming-guide/#watermarks-and-late-data) explains why event-time triggers can yield later updates.
2. **Compare.** For a weekly cycle, start with the eight most recent eligible windows at the same business weekday and time from the previous twelve weeks. Use an average of per-window proportions when a typical window is the target. Pool counts when a typical row is the target. Set the choice in the policy. Never include the current window in its own reference. Track holiday, planned release and daylight-saving exceptions explicitly. Compare against last-window and seasonal naïve methods during evaluation. [Hyndman and Athanasopoulos](https://otexts.com/fpp3/toolbox.html) describe seasonal naïve forecasting and rolling-origin evaluation.
3. **Warm up.** Until enough reference windows exist, return `warming_up` with the missing count. A trusted historical backfill can shorten this stage if the comparability checks pass. Keep checking contracts, deadlines and explicit owner thresholds. A coarser seasonal parent can support a provisional comparison if validated separately. Never silently downgrade to a global baseline.
4. **Calibrate.** Reconstruct earlier effects as they would have been computed then, including reference updates, suppression and late events. Stratify by metric, reference recipe, exposure bands and other material context. For exploratory scoring, sort past absolute effects and use a preselected nearest-rank quantile, e.g. 0.95 or 0.99. Require a strict exceedance and a separate owner-specified minimum meaningful change. Retain the rank, history count, exposure band and floor. If history is short, keep the score descriptive. A stratum with eight weekly comparisons has only eight observations of variability. Even under exchangeability the smallest possible conservative rank tail fraction `(1 + count(past >= now)) / (1 + history_size)` is 1/9. Pooling across slots or tables needs its own held-out validation. A rank in an autocorrelated history is descriptive.
5. **Confirm.** Compare one-window, two-consecutive and two-of-three rules in replay, counting distinct final windows only. A candidate should concern a consistent metric and direction. For mix shifts also check the leading contributors. Gaps break consecutive evidence. An open incident stays open with unknown current coverage until fresh evidence returns. Consider two consecutive windows below a lower threshold for recovery. Use a separate immediate path for verified hard-contract violations requiring urgent action.
6. **Group.** Aggregate related symptoms by owner, dataset, contract and incident interval. Retain child evidence and route distinct actions separately. Silence duplicates while open, track suppressed counts and reassess escalation as impact changes. [Alertmanager](https://prometheus.io/docs/alerting/latest/alertmanager/) provides examples of grouping and inhibition. A notification cap is a last resort with explicit overflow reporting.
7. **Protect the reference.** Record every scored window, including flagged windows. Quarantine suspected incidents from adaptive reference updates and retain a versioned approved anchor to expose gradual deterioration. Freeze updates during an open incident. Track the fraction quarantined and age of the reference. A stale reference requires review. Excluding every unusual window forever can narrow the baseline, amplify alarms and introduce selection bias. Let adjudicated benign windows re-enter by policy, independently of whether a notification was muted. For an accepted regime change, explicitly version and rebuild the reference and calibration history.

The service should expose the full chain from effect to alert, including why it abstained. An illustrative message is “Missing tax region rose from 1% to 8% of 12,000 invoices, above the 3% export limit for two complete windows. Export rejected. Owner — Billing. Check the region mapping release.” Include baseline counts, dates, current counts, data revision, comparison policy, evidence links, incident ID and recovery condition.

## Formal options and limits

A count over a complete partition describes that partition exactly. Statistical uncertainty enters when predicting future variation, generalizing from sampled rows, or evaluating an unobserved generating process. An exact SQL count alone cannot justify independent draws. The following are optional diagnostics with explicit assumptions.

**Ordered data.** Suppose two fixed-size, representative samples of sizes m and n each contain independent, identically distributed draws within the sample. At fixed time, apply the one-sample Dvoretzky–Kiefer–Wolfowitz inequality to each with failure probability α/2 and take the union bound. For the observed exact maximum cumulative difference D at the monitored cuts, a lower confidence bound on the true full CDF distance at confidence at least 1−α is

```text
max(0, D − sqrt(log(4/α)/(2m)) − sqrt(log(4/α)/(2n)))
```

This follows from the triangle inequality and [Howard and Ramdas, equation 13](https://arxiv.org/pdf/1906.09712). It allows ties. Avoid a continuous-distribution [two-sample KS p-value](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html) on rounded, binned or clustered observations. With m=n=5,000 and α=0.01 the subtraction is about 4.90 percentage points. For a 5-point materiality floor, a 7-point observed gap is inconclusive under this bound. A weighted average of historical windows with different distributions does **not** satisfy the simple pooled-sample premise.

**Categorical data.** For two independent IID samples with a fixed K-category dictionary, a conservative analogue follows from two facts. The expected TV of an empirical distribution from its truth is at most `0.5 sqrt((K−1)/n)` by Cauchy–Schwarz applied to multinomial standard deviations. Each draw changes the two-sample TV by at most the reciprocal of its sample size. Apply the upper tail of [bounded differences](https://ocw.mit.edu/courses/18-226-probabilistic-methods-in-combinatorics-fall-2022/mit18_226_f22_lec18-23.pdf) to the empirical distance and the triangle inequality to its expectation. A lower bound with confidence at least 1−α on population TV for that dictionary is

```text
max(0, observed_TV
       − 0.5 × (sqrt((K−1)/m) + sqrt((K−1)/n))
       − sqrt(0.5 × (1/m + 1/n) × log(1/α)))
```

With m=n=2,000, K=200 and α=0.01 the subtraction is 0.3634. That can be too conservative for practical use. A smaller dictionary or more data can help, at the cost of sensitivity to rare categories or extra delay. Both bounds require additional accounting for approximation error.

**Many decisions.** With 1,000 hourly tests and 1% marginal false-positive probability under the null, expect 240 false flags per day by linearity, even if dependent. For valid p-values in a fixed family, [Benjamini and Yekutieli, theorems 1.2–1.3](https://www.math.tau.ac.il/~ybenja/MyPapers/benjamini_yekutieli_ANNSTAT2001.pdf) explain positive dependence assumptions for BH and the harmonic correction for arbitrary dependence. This controls the expected proportion of false discoveries among rejections for the family. An owner’s weekly count of useless pages is a different quantity. For a finite, prespecified family of M comparisons, allocating α/M per bound gives simultaneous coverage by union bound. For 720,000 comparisons and a 5% family budget the ordered-data subtraction at 5,000 rows on each side rises to 8.45 points. Either approach requires valid input tests and careful accounting for adaptive selection.

**Repeated looks.** Persistence buys less than independent trials suggest. As an analytic example, let null flags form a stationary first-order Markov chain, with marginal probability p=0.01 and probability r of another flag after one. If one clean observation resets the rule, starts of runs of at least two flags have probability `P(0,1,1) = p(1−r)r` per step. For 1,000 hourly monitors over a week this gives 16.6 expected starts when r=0.01 and 420 when r=0.5. This counts starts before grouping, under the stated toy model. It explains why overlapping windows, shared references and source-level shocks belong in replay.

For true continuous testing, distinguish the probability of **ever** crossing a boundary from the **average time** to a false alarm. [Howard and Ramdas](https://arxiv.org/abs/1906.09712) give time-uniform confidence sequences for quantiles of IID streams. [Shin, Ramdas and Rinaldo](https://arxiv.org/abs/2203.03532) give average-run-length guarantees for sequential change detection under specified null classes. [Cobb et al.](https://arxiv.org/abs/2108.00883) use simulation to target sequential false-alarm behavior, and [Alibi Detect](https://docs.seldon.ai/alibi-detect/cd) documents the overlapping-window problem. None confers automatic guarantees on a seasonally changing, retrained, deduplicated SQL-and-stream fleet. A suitable later experiment is a bounded failure-rate process with a defensible conditional-mean limit and an explicit reset policy.

## Replay and release criteria

- **Split chronologically.** Fit bins and dictionary, calibrate candidates, select settings, then evaluate on untouched later periods. Reconstruct knowledge as of each decision, including labels and backfills. Include at least one separate source or tenant if transferring settings. Report loss of coverage from warm-up. For dependence sensitivity, compare contiguous block resamples across multiple block lengths, preserving cross-monitor alignment. [Forecasting: Principles and Practice, chapter 12](https://otexts.com/fpp3/advanced.html) discusses dependence-preserving block resampling. Resampling a short history cannot create unobserved holidays or regimes.
- **Test clean and harmful changes separately.** Include normal seasonality, campaigns, missing source coverage, unit conversions, stable median with growing tail, nulls, new category, slow drift, one-window shock, joint-only swap, rare segment disappearance, delayed partitions, replay and duplicate events. Inject before profiling where possible. Report results by effect, volume, duration and lag. Synthetic sensitivity and expert-adjudicated precision belong in separate tables.
- **Match one to one.** Predefine incident start, end, action deadline, owner, scope and acceptable evidence. In delivery order, match each alert to the earliest unmatched compatible incident active before its deadline. Report late matches and duplicates separately. Include the full wall-clock delay from onset, including finalization and delivery. Count incidents missed during warm-up or loss of coverage in end-to-end recall and also show eligible-only recall.
- **Score the operator experience.** Report false notifications per owner-week, fraction of weeks exceeding budget, precision on adjudicated pages, unknown-label fraction, deadline recall, median and tail delay among detections, time to recovery, duplicates, muted volume, coverage and cost. Sample silent periods for missed incidents and adjudicate without showing the operator which policy fired. Precision alone cannot reveal misses. [Google SRE](https://sre.google/workbook/alerting-on-slos/) motivates the precision, recall, detection and reset trade-off. [Kim et al.](https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf) show how point adjustment can inflate time-series scores.
- **Publish uncertainty.** Zero bad weeks in 12 independent, identically distributed weeks gives a one-sided 95% exact upper bound of `1 − 0.05^(1/12) = 22.1%` on the probability of a bad week by inverting the probability of zero events. At 59 such weeks it is 4.95%. See the [exact binomial interval](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html). Correlated weeks or teams sharing outages invalidate this simple calculation.
- **Choose under constraints.** Compare the original median rule on the same population, explicit contracts alone, seasonal effects alone and the full incident policy. For each owner, predeclare allowable burden, critical recall, deadline and coverage. Among feasible policies prefer the least complex one within uncertainty of the best recall. If no candidate clears held-out goals or evidence is too sparse, keep statistical alerts in shadow mode. Keep hard contracts independently operable. Any retuning after seeing the final period requires new evaluation data.
