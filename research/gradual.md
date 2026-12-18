# Investigating a series of small changes

A slow increase in missing prices can affect many purchases well before one window crosses an ordinary threshold. The [Rust gradual diagnostic](../src/gradual.rs) accumulates small deviations from an established seasonal reference. Use its crossings to investigate a run of windows. It sends no notifications, changes no incident state outside the call and makes no claim about statistical significance.

**The same benign readings produced a review in 3 of 200 histories in one order and 200 of 200 histories in another.** The ordering experiment below explains why a row shuffle can give a misleading impression of a detector's attention cost.

## Method and choices

[Page's continuous inspection work](https://doi.org/10.1093/biomet/41.1-2.100) is the historical precedent. We adapt the [NIST tabular cumulative sum equations](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm), which express accumulation in the units of the observation. For history of length L, the conventional positive recursion starting from zero equals the largest nonnegative suffix sum by repeatedly expanding the recurrence. Sketchy uses two modifications for investigation. Limit suffixes to a configurable recent horizon, and cap the positive influence of each window at half the threshold. This bounds the age of evidence and prevents a single large excursion from crossing on its own. Keep ordinary incident rules for severe spikes.

For each supported tick, take the signed change d against the [same frozen seasonal slot](../src/monitor.rs) used by replay. Set s to +1 for increases and −1 for decreases. Choose a positive allowance k per tick, a positive cumulative threshold H and a lookback L. Define

```text
increment[t] = min(H / 2, s × d[t] − k)
score[t] = max(0, sum of increments on each suffix ending at t of length 1..L)
```

The maximum considers only consecutive eligible ticks. Opposing changes can remove accumulated evidence. Each eligible tick has equal weight even when volume varies. The implementation scans at most 256 increments per tick and retains at most L increments in the chart. Input windows, monitor references and output crossings have their own memory costs. This is a finite replay with 1–2,048 input windows and at most 100,000 window-bin pairs.

- Enter a review when the score reaches H. Count all above-threshold ticks, issue one crossing, then re-arm when the score falls below H/2. Comparisons at H include a relative tolerance of 1e−12. The `since` field identifies the start of a maximizing suffix, choosing the shortest exact tie. It does not establish when a defect began.
- Gaps, incomplete windows, training or insufficient support reset this diagnostic. A crossing after a gap can describe the same underlying fault as one before the gap. Treat the gap as lost evidence. An active operational incident still needs independent recovery checks.
- `scored_ticks + skipped_ticks` is the input length. `training_ticks`, `incomplete_ticks` and `insufficient_ticks` split the skipped observations. `missing_ticks` counts internal absent ticks separately. Supply a manifest to detect a missing prefix or suffix. No supported observations yield null latest and peak. A final skipped window yields a null latest even after earlier observations.
- Inspect `static_breach_ticks` for comparison with the selected policy rule, before persistence and grouping. Ordinary volume uses absolute change while the chart preserves its sign. The existing rate rules check increases. Decrease charts therefore need a separate interpretation.

### Choosing the measurement

| Signal | Signed change d | Row support in the report |
|---|---|---|
| `nulls`, `invalid` | Current fraction minus pooled reference fraction | Total rows |
| `tail` | Change in fraction at or above the last numeric cut | Valid numeric rows only, with the separately trained valid reference when needed |
| `volume` | Current count divided by mean reference count, minus one | Current total and pooled reference rows. A confirmed zero is eligible after training. |

Pick a signal configured in the policy. An unsigned shape distance lacks a signed direction, so the diagnostic rejects it. For example, choose a high-price cut of £100 and follow the proportion above it. Consult the original denominators. [Datadog's alerting guide](https://www.datadoghq.com/blog/alerting-101-metric-checks/) illustrates how percentage changes from small baselines can exaggerate minor count changes. Thin cohorts merit separate replay and support thresholds.

## Example request

Send this object to `gradual` with the [same CLI, MCP or API contract](api.md). It shows a small sustained increase in missingness while the static rule stays quiet. With a 5% reference, 7% missingness adds 1.5 percentage points per tick after the allowance. The crossing at tick 2 has score 0.03. These values illustrate the arithmetic only.

```json
{
  "policy": {
    "series": "sales.v1", "layout": {"column":"price","cuts":[5]},
    "train":1, "min_rows":200, "period":1, "open_after":1, "close_after":2,
    "rules":[{"signal":"nulls","threshold":0.04,"action":"review"}]
  },
  "signal":"nulls", "direction":"increase", "allowance":0.005, "threshold":0.03, "lookback":12,
  "windows":[
    {"series":"sales.v1","layout":{"column":"price","cuts":[5]},"tick":0,"complete":true,"bins":[950,0],"nulls":50,"invalid":0},
    {"series":"sales.v1","layout":{"column":"price","cuts":[5]},"tick":1,"complete":true,"bins":[930,0],"nulls":70,"invalid":0},
    {"series":"sales.v1","layout":{"column":"price","cuts":[5]},"tick":2,"complete":true,"bins":[930,0],"nulls":70,"invalid":0}
  ]
}
```

## How order changes the decision

[Mortarino's analysis of correlated observations](https://www.sis-statistica.org/old/htdocs/files/pdf/atti/RSMi0602p233-236.pdf) motivates the dependence experiment. [NIST's discussion of average run length](https://itl.nist.gov/div898/handbook/pmc/section3/pmc3231.htm) explains why choosing a limit requires assumptions. Our clipped, finite-lookback chart and seasonal estimation have no advertised run-length guarantee.

Run `cargo test --locked --test gradual -- --nocapture` to reproduce the [Rust experiment](../tests/gradual.rs). Each synthetic history trains on one 1,000-row window containing 50 nulls. The next 128 windows each have 1,000 rows. Exactly 64 windows contain 40 nulls and 64 contain 60. All are benign by construction. We use 200 seeds per arrangement, shuffling single windows in one and blocks of eight identical windows in the other. These are balanced permutations, so even the single-window arrangement has a fixed total. This isolates order while holding all per-window counts and the baseline fixed. The 4 percentage point static threshold has zero breaches in both.

With L = 12 and k = 0.005, the triples below give histories with a crossing, total crossings and ticks above or at the threshold. Each cell covers 200 histories, or 25,600 evaluated ticks. The final two columns use separate deterministic 24-tick step scenarios and report the first crossing after the shift.

| H | Singles | Blocks of eight | +1 pp step | +1.5 pp step |
|---|---|---|---|---|
| 0.03 | 129 / 188 / 453 | 200 / 900 / 8,675 | Tick 6 | Tick 3 |
| 0.06 | 3 / 3 / 5 | 200 / 434 / 4,298 | Tick 12 | Tick 6 |
| 0.09 | 0 / 0 / 0 | 0 / 0 / 0 | Miss | Tick 9 |

The largest +1 point step score is 12 × (0.01 − 0.005) = 0.06. Raising H beyond that silently gives up the ability to detect a steady +1 point fault, regardless of duration. For a separate ramp of 5.5%, 6%, 6.5%, 7%, 7.5%, 7.5%, 7.5% missingness, H = 0.03 crosses on tick 4 while the static rule never fires. A lone 95% null spike from rest triggers the static rule alone. Each chart covers failures the other misses.

**Operational implication.** Fit k, H and L on complete chronological histories including correlated but legitimate runs, then test a frozen choice on disjoint periods. Evaluate the joint interruption burden from checking several signals and directions. Keep separate counts of missed short and steady faults. The current calibration operation evaluates the ordinary rules only. Score these review crossings separately before considering any escalation. A persistent scheduled change, a stale baseline and real damage can all produce the same score.

Sources checked 2026-12-17.
