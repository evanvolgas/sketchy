//! Propose a frozen policy from time-ordered counts. Only tuning scores can
//! choose a candidate. The subsequent holdout may veto it, never retune it.
mod csv;
mod inject;
mod replay;
mod season;
mod shadow;
mod trial;
#[cfg(feature = "history")]
pub mod watch;

use crate::{
    Action, Counts, Layout, Policy, Rule, Signal, Window,
    calibration::{Costs, Interval},
};
use anyhow::{Result, ensure};
pub use csv::learn_csv;
use replay::{Block, Score, State, Values};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
pub use shadow::Shadow;
pub use trial::Trial;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Sample {
    /// Omit everywhere for a contiguous history numbered from zero.
    tick: Option<u64>,
    #[serde(default = "complete")]
    complete: bool,
    bins: Vec<u64>,
    nulls: u64,
    invalid: u64,
}

fn complete() -> bool {
    true
}
fn min_rows() -> u64 {
    100
}
fn budget_ticks() -> u64 {
    30
}
fn max_false_opens() -> usize {
    2
}
fn costs() -> Costs {
    Costs {
        miss: 50.,
        false_open: 1.,
        late_tick: 0.25,
        false_active_tick: 0.25,
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Learn {
    series: String,
    layout: Layout,
    /// 48..2048 consecutive, complete windows. The first half must be trusted.
    /// Use a fixed layout and consistently scheduled ticks for the full history.
    history: Vec<Sample>,
    /// Defaults to shape, nulls, volume and (for numeric data) invalid.
    signals: Option<Vec<Signal>>,
    /// Override automatic season discovery. One means no seasonality.
    period: Option<u64>,
    #[serde(default = "min_rows")]
    min_rows: u64,
    /// Hard cap on unmatched incident openings in any budget_ticks span.
    #[serde(default = "max_false_opens")]
    max_false_opens: usize,
    #[serde(default = "budget_ticks")]
    budget_ticks: u64,
    /// Optional reviewed incident intervals after training. All other ticks
    /// must have been adjudicated clean when this field is provided.
    incidents: Option<Vec<Interval>>,
    /// Applies to reviewed incidents only. Defaults to zero missed incidents.
    #[serde(default)]
    max_misses: usize,
    #[serde(default = "costs")]
    costs: Costs,
}

fn validate_budget(span: u64, c: Costs) -> Result<()> {
    ensure!(span > 0 && span <= 2048, "budget_ticks must be 1..2048");
    ensure!(
        c.miss > 0.
            && c.false_open > 0.
            && [c.miss, c.false_open, c.late_tick, c.false_active_tick]
                .iter()
                .all(|v| (0.0..=1e12).contains(v)),
        "invalid costs"
    );
    Ok(())
}

impl Learn {
    fn windows(&mut self) -> Result<Vec<Window>> {
        self.layout.normalize_zeros();
        self.layout.validate()?;
        ensure!(!self.series.trim().is_empty(), "empty series name");
        let n = self.history.len();
        ensure!(
            (48..=2048).contains(&n) && n * self.layout.width() <= 100_000,
            "need 48..2048 windows and at most 100000 histogram cells"
        );
        let bytes = self.series.len()
            + self.layout.column.len()
            + self.layout.levels.iter().map(String::len).sum::<usize>();
        ensure!(
            bytes <= 16384 && bytes * n <= 4_000_000,
            "expanded profile labels too large"
        );
        let first = self.history[0].tick;
        let start = first.unwrap_or_default();
        ensure!(
            start.checked_add(n as u64).is_some(),
            "no tick available after holdout"
        );
        std::mem::take(&mut self.history)
            .into_iter()
            .enumerate()
            .map(|(i, s)| {
                let tick = start + i as u64;
                ensure!(
                    s.tick == first.map(|_| tick) && s.complete,
                    "expected consecutive complete history at tick {tick}"
                );
                let counts = Counts {
                    bins: s.bins,
                    nulls: s.nulls,
                    invalid: s.invalid,
                };
                counts.validate(&self.layout)?;
                Ok(Window {
                    series: self.series.clone(),
                    layout: self.layout.clone(),
                    tick,
                    complete: true,
                    counts,
                })
            })
            .collect()
    }

    pub fn run(mut self) -> Result<Value> {
        let windows = self.windows()?;
        let half = windows.len() / 2;
        let end = windows.len() * 3 / 4;
        let numeric = !self.layout.cuts.is_empty();
        let mut signals = self.signals.take().unwrap_or_else(|| {
            let mut s = vec![Signal::Shape, Signal::Nulls, Signal::Volume];
            if numeric {
                s.push(Signal::Invalid);
            }
            s
        });
        // Coordinate descent is order dependent. Do not let the caller's
        // field order change which candidate survives the search.
        signals.sort_unstable_by_key(|s| match s {
            Signal::Shape => 0,
            Signal::Nulls => 1,
            Signal::Volume => 2,
            Signal::Invalid => 3,
            Signal::Tail => 4,
        });
        ensure!(
            numeric || !signals.contains(&Signal::Invalid),
            "invalid requires numeric data"
        );
        validate_budget(self.budget_ticks, self.costs)?;
        let mut template = Policy {
            series: self.series.clone(),
            layout: self.layout.clone(),
            train: 1,
            min_rows: self.min_rows,
            period: self.period.unwrap_or(1),
            open_after: 1,
            close_after: 2,
            rules: signals
                .iter()
                .map(|&signal| Rule {
                    signal,
                    action: Action::Incident,
                    threshold: 1.,
                    urgent_threshold: None,
                    phase_scale: vec![],
                })
                .collect(),
        };
        template.validate()?;
        let needs_valid = template.training_contract().3;
        for w in &windows[..half] {
            let count = if needs_valid {
                w.counts.valid()
            } else {
                w.counts.rows()
            };
            ensure!(
                count >= self.min_rows,
                "insufficient support at tick {} for selected signals",
                w.tick
            );
        }
        let discovery = if self.period.is_none() {
            let result = season::discover(&windows[..half], &signals, self.min_rows)?;
            template.period = result.period;
            Some(result)
        } else {
            None
        };
        let period = template.period as usize;
        ensure!(
            period <= 168 && period * 6 <= half,
            "period needs six training cycles and cannot exceed 168"
        );
        // Only complete cycles from the trusted prefix enter the baseline.
        template.train = (half / period) as u64;
        let split = period * template.train as usize;
        let last = windows.last().unwrap().tick;
        let labels = self.incidents.as_deref().unwrap_or_default();
        ensure!(
            labels.iter().all(|l| l.first >= windows[half].tick
                && l.first <= l.last
                && l.last <= last
                && (l.first >= windows[end].tick || l.last < windows[end].tick)
                && l.signal.is_none_or(|s| signals.contains(&s)))
                && labels.windows(2).all(|p| p[0].last < p[1].first),
            "incidents must be ordered, disjoint, monitored and entirely within tuning or holdout"
        );
        let (tune_labels, test_labels) =
            labels.split_at(labels.partition_point(|l| l.first < windows[end].tick));
        let mut reference = shadow::freeze(&template, &windows[..split], last)?;
        scale_for_season(&mut template, &reference.slots);
        let tuning = Block::new(
            &template,
            &reference.slots,
            &windows[split..end],
            tune_labels,
            false,
            self.budget_ticks,
        )?;
        let mut report = json!({
            "shadow_only":true, "status":"abstain", "policy":null, "reference":null,
            "history_reviewed":self.incidents.is_some(),
            "period":period, "season_discovery": discovery,
            "training_ticks":split, "tuning_from":windows[split].tick,"holdout_from":windows[end].tick,"through_tick":last,
            "budget":{"max_false_opens":self.max_false_opens,"budget_ticks":self.budget_ticks,"max_misses":self.max_misses},
            "costs":self.costs,
        });
        let (bounds, background) =
            noise_estimates(&template, &tuning, &reference.slots, &windows[..split])?;
        report["noise"] = json!(bounds);
        let (best, candidates) = select(
            &self,
            &tuning,
            &template,
            &bounds,
            windows[0].tick,
            &background,
        );
        report["candidates"] = candidates;
        let Some((policy, score, mut state)) = best else {
            report["blockers"] = json!(["too_little_background"]);
            return Ok(report);
        };
        report["tuning"] = json!(score);
        if !score.eligible() {
            report["blockers"] = json!(score.blockers);
            return Ok(report);
        }
        let test = Block::new(
            &policy,
            &reference.slots,
            &windows[end..],
            test_labels,
            true,
            self.budget_ticks,
        )?;
        let mut result = test.score(&self, &policy, &mut state);
        if score.missed + result.missed > self.max_misses && result.missed <= self.max_misses {
            result.blockers.push("miss_budget_exceeded");
        }
        let mut limits = vec![];
        if self.incidents.is_none() {
            limits.push("unreviewed_history");
            if let Some(hint) = tuning.review_hint(&policy, &background, &bounds) {
                limits.push("isolated_tuning_change");
                report["review_hint"] = hint;
            }
        }
        if test_labels.is_empty() {
            limits.push("no_labeled_holdout_failures");
        }
        if ((windows.len() - end) as u64) < self.budget_ticks {
            limits.push("shorter_than_one_budget_span");
        } else if !result.coverage.full_budget_span {
            limits.push("no_full_supported_budget_span");
        }
        if bounds
            .iter()
            .any(|b| b.largest_row_fraction > 10. * b.median_row_fraction)
        {
            limits.push("uneven_seasonal_support");
        }
        report["evidence_limits"] = json!(limits);
        report["holdout"] = json!(result);
        report["blockers"] = json!(result.blockers);
        if result.eligible() {
            report["status"] = json!("shadow");
            reference.advance(&policy, state.streaks, last)?;
            report["reference"] = json!(reference);
            report["policy"] = json!(policy);
        }
        Ok(report)
    }
}

// Different seasonal traffic levels can have very different sampling noise.
// Use expected support only. An outage cannot raise its own alert threshold.
fn scale_for_season(policy: &mut Policy, slots: &[Counts]) {
    for rule in &mut policy.rules {
        if rule.signal == Signal::Volume {
            continue;
        }
        let support = slots
            .iter()
            .map(|s| match rule.signal {
                Signal::Shape | Signal::Tail => s.valid(),
                _ => s.rows(),
            })
            .collect::<Vec<_>>();
        let mut sorted = support.clone();
        sorted.sort_unstable();
        if sorted[sorted.len() - 1] <= 2 * sorted[0] {
            continue;
        }
        let typical = sorted[sorted.len() / 2] as f64;
        rule.phase_scale = support
            .iter()
            .map(|&n| (typical / n as f64).sqrt().clamp(0.25, 4.))
            .collect();
    }
}

// Noise scales are per signal. Sweep sensitivity jointly so the interruption
// budget applies to the entire series, including correlated breaches.
#[derive(serde::Serialize)]
struct Noise {
    signal: Signal,
    supported_ticks: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    phase_scale: Vec<f64>,
    median: f64,
    interquartile_range: f64,
    peak: f64,
    p99: f64,
    median_row_fraction: f64,
    largest_row_fraction: f64,
}

fn noise_estimates(
    template: &Policy,
    block: &Block,
    slots: &[Counts],
    training: &[Window],
) -> Result<(Vec<Noise>, Vec<Values>)> {
    // Estimate the everyday noise floor on trusted data, leaving each
    // observation out of its own seasonal reference.
    let mut residuals: Vec<Values> = Vec::with_capacity(training.len());
    for w in training {
        let mut base = slots[(w.tick % template.period) as usize].clone();
        for (a, b) in base.bins.iter_mut().zip(&w.counts.bins) {
            *a -= b;
        }
        base.nulls -= w.counts.nulls;
        base.invalid -= w.counts.invalid;
        let e = crate::compare_validated_layout(
            &template.layout,
            &base,
            template.train - 1,
            &w.counts,
        )?;
        residuals.push(
            template
                .rules
                .iter()
                .map(|r| r.signal.measure(&e, template.min_rows))
                .collect(),
        );
    }

    let mut bounds = Vec::new();
    for (i, rule) in template.rules.iter().enumerate() {
        let mut deltas = block.background(i, rule, template.period);
        if deltas.len() < 8 {
            return Ok((vec![], residuals));
        }
        deltas.extend(residuals.iter().zip(training).filter_map(|(r, w)| {
            r[i].map(|v| v / rule.scale((w.tick % template.period) as usize))
        }));
        deltas.sort_by(f64::total_cmp);
        let quantile = |q: usize| deltas[(q * deltas.len()).div_ceil(100) - 1];

        let mut resolution = slots
            .iter()
            .map(|s| {
                let n = match rule.signal {
                    Signal::Shape | Signal::Tail => s.valid(),
                    _ => s.rows(),
                };
                template.train as f64 / n as f64
            })
            .collect::<Vec<_>>();
        resolution.sort_by(f64::total_cmp);
        bounds.push(Noise {
            signal: rule.signal,
            supported_ticks: deltas.len(),
            phase_scale: rule.phase_scale.clone(),
            median: quantile(50),
            interquartile_range: quantile(75) - quantile(25),
            peak: quantile(100),
            p99: quantile(99),
            median_row_fraction: resolution[resolution.len() / 2],
            largest_row_fraction: resolution[resolution.len() - 1],
        });
    }
    Ok((bounds, residuals))
}

impl Noise {
    fn rule(&self, factor: f64, open_after: u64) -> Rule {
        let center = self.median.max(0.);
        let noise = self.interquartile_range.max(self.median_row_fraction);
        let high = self.peak.max(center);
        let cap = if self.signal == Signal::Volume {
            f64::MAX
        } else {
            // Even in the quietest slot, keep the effective share limit
            // at or below 100 percentage points.
            1. / self.phase_scale.iter().copied().fold(1., f64::max)
        };
        let threshold = (center + factor * noise).min(high + 2. * noise).min(cap);
        // A single unreviewed extreme must not set the emergency threshold.
        let urgent = (self.p99.max(center) + noise)
            .min(center + 5. * noise)
            .max(threshold * 1.5)
            .min(cap);
        Rule {
            signal: self.signal,
            action: Action::Incident,
            threshold,
            phase_scale: self.phase_scale.clone(),
            urgent_threshold: (open_after > 1 && urgent > threshold).then_some(urgent),
        }
    }
}

type Choice = (Policy, Score, State);

fn select(
    request: &Learn,
    tuning: &Block,
    template: &Policy,
    bounds: &[Noise],
    start: u64,
    background: &[Values],
) -> (Option<Choice>, Value) {
    // Start near the center of the search so equal scores on constant
    // history don't automatically prefer the most sensitive policy.
    const FACTORS: [f64; 11] = [2.5, 2., 3., 1.5, 4., 5., 6., 8., 10., 1., f64::INFINITY];
    let mut tested = 0;
    let mut eligible = 0;
    // Small challenges and review burden break cost ties only. They
    // never override a known miss, failed budget or primary challenge.
    let rank = |s: &Score| {
        (
            s.blockers.len(),
            s.missed,
            s.cost,
            s.background_review_only_ticks,
            s.sensitivity_cost,
        )
    };
    let mut seen = std::collections::HashSet::new();
    let mut evaluate = |policy: Policy, best: &mut Option<Choice>| {
        let thresholds = policy
            .rules
            .iter()
            .map(|r| r.threshold.to_bits())
            .collect::<Vec<_>>();
        if !seen.insert((policy.open_after, thresholds)) {
            return;
        }
        let mut state = State::default();
        let mut score = tuning.score(request, &policy, &mut state);
        score.penalize_background(request, &policy, start, background);
        tested += 1;
        eligible += usize::from(score.eligible());
        if best
            .as_ref()
            .is_none_or(|(_, prev, _)| rank(&score) < rank(prev))
        {
            *best = Some((policy, score, state));
        }
    };
    let mut winner: Option<Choice> = None;
    if !bounds.is_empty() {
        for open_after in [1, 2, 3] {
            let mut best = None;
            // First try a common sensitivity across all signals.
            for factor in FACTORS {
                let rules = bounds.iter().map(|b| b.rule(factor, open_after)).collect();
                evaluate(
                    Policy {
                        open_after,
                        rules,
                        ..template.clone()
                    },
                    &mut best,
                );
            }
            // Refine each signal in turn, scoring the whole series each time.
            // Cap the search even on wide layouts. Repeatedly fitting each
            // signal on its own would ignore simultaneous incident openings.
            for (i, b) in bounds.iter().enumerate() {
                for factor in FACTORS {
                    let mut policy = best.as_ref().unwrap().0.clone();
                    let rule = b.rule(factor, open_after);
                    if policy.rules[i].threshold != rule.threshold {
                        policy.rules[i] = rule;
                        evaluate(policy, &mut best);
                    }
                }
            }
            if let Some(choice) = best
                && winner
                    .as_ref()
                    .is_none_or(|(_, prev, _)| rank(&choice.1) < rank(prev))
            {
                winner = Some(choice);
            }
        }
    }
    (winner, json!({"tested":tested,"eligible":eligible}))
}
