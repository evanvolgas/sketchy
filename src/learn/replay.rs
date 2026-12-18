//! Measure each real window and its counterfactuals once. Every candidate then
//! runs the production streak rules on exactly the same data.
use super::{Learn, inject::perturb_counts};
use crate::{
    Counts, Policy, Signal, Window,
    calibration::{Costs, Interval},
    compare_validated_layout,
    monitor::Streak,
};
use anyhow::Result;
use serde::Serialize;
use std::collections::VecDeque;

pub(super) type Values = Vec<Option<f64>>;

struct Trial {
    rule: usize,
    group: usize,
    changed: Vec<Values>,
}

struct Row {
    actual: Values,
    trials: Vec<Trial>,
    incident: Option<usize>,
}

pub(super) struct Block<'a> {
    first: u64,
    rows: Vec<Row>,
    labels: &'a [Interval],
    scenarios: Vec<Scenario>,
    coverage: Coverage,
}

#[derive(Clone, Serialize)]
struct Scenario {
    signal: Signal,
    change: f64,
    duration: usize,
    tested: usize,
    tested_phases: usize,
    sensitivity_check: bool,
    skipped: usize,
    missed: usize,
    delay_ticks: usize,
}

// A replay tracks fresh, series-level openings. A rule joining an already
// active episode cannot masquerade as a newly detected failure.
#[derive(Clone, Default)]
pub(super) struct State {
    pub(super) streaks: Vec<Streak>,
    rolling: Rolling,
    rule_openings: u8,
    active: bool,
}

#[derive(Clone, Default)]
struct Rolling {
    span: u64,
    unmatched: VecDeque<u64>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Feedback {
    /// Fully reviewed batch. Times outside these inclusive intervals count as clean.
    pub incidents: Vec<Interval>,
    #[serde(default = "super::budget_ticks")]
    pub budget_ticks: u64,
    #[serde(default = "super::max_false_opens")]
    pub max_false_opens: usize,
    #[serde(default)]
    pub max_misses: usize,
    #[serde(default = "super::costs")]
    pub costs: Costs,
}

// A retrospective review needs the decisions that were actually made.
// Retain those facts without retaining incoming rows or repeated histograms.
#[derive(Serialize, serde::Deserialize)]
pub(super) struct Entry {
    pub tick: u64,
    pub status: String,
    pub incident: bool,
    transition: Option<String>,
    signals: Vec<Observation>,
}

#[derive(Serialize, serde::Deserialize)]
struct Observation {
    signal: Signal,
    value: Option<f64>,
    threshold: f64,
    breached: bool,
    urgent: bool,
    active: bool,
    transition: Option<String>,
}

impl Entry {
    pub fn supported(&self, policy: &Policy) -> bool {
        self.signals.len() == policy.rules.len() && self.signals.iter().all(|s| s.value.is_some())
    }
}

impl From<&crate::Decision> for Entry {
    fn from(d: &crate::Decision) -> Self {
        Self {
            tick: d.tick,
            status: d.status.clone(),
            incident: d.incident,
            transition: d.transition.clone(),
            signals: d
                .signals
                .iter()
                .map(|s| Observation {
                    signal: s.signal,
                    value: s.value,
                    threshold: s.threshold,
                    breached: s.breached,
                    urgent: s.urgent,
                    active: s.active,
                    transition: s.transition.map(str::to_owned),
                })
                .collect(),
        }
    }
}

impl Feedback {
    pub fn review(&self, policy: &Policy, decisions: &[Entry]) -> Result<Score> {
        super::validate_budget(self.budget_ticks, self.costs)?;
        let labels = &self.incidents;
        anyhow::ensure!(
            labels.iter().all(|l| l.first >= decisions[0].tick
                && l.first <= l.last
                && l.last <= decisions.last().unwrap().tick
                && l.signal
                    .is_none_or(|s| policy.rules.iter().any(|r| r.signal == s)))
                && labels.windows(2).all(|pair| pair[0].last < pair[1].first),
            "feedback requires ordered, disjoint incidents entirely within the scored batch"
        );
        let mut score = Score {
            ticks: decisions.len(),
            coverage: Coverage::measure(
                policy,
                self.budget_ticks,
                decisions.iter().map(|d| {
                    let label = labels.get(labels.partition_point(|l| l.last < d.tick));
                    let background = label.is_none_or(|l| l.first > d.tick);
                    (d.tick, background, d.signals.iter().map(|r| r.value))
                }),
            ),
            missed: labels.len(),
            outcomes: labels.iter().map(Outcome::new).collect(),
            ..Score::default()
        };
        let mut budget = Rolling {
            span: self.budget_ticks,
            ..Rolling::default()
        };
        for d in decisions {
            let idx = labels.partition_point(|l| l.last < d.tick);
            let event = labels.get(idx).filter(|l| l.first <= d.tick).map(|_| idx);
            score.review_ticks += usize::from(d.status == "review");
            score.background_review_only_ticks +=
                usize::from(event.is_none() && !d.incident && d.status == "review");
            score.record(
                d.tick,
                d.incident,
                d.transition.as_deref() == Some("opened"),
                event,
                d.signals.iter().map(|s| Fact {
                    signal: s.signal,
                    supported: s.value.is_some(),
                    breached: s.breached,
                    opened: s.transition.as_deref() == Some("opened"),
                }),
                &mut budget,
            );
        }
        score.totals(self.max_false_opens, self.max_misses, self.costs);
        Ok(score)
    }
}

impl State {
    fn step(&mut self, policy: &Policy, tick: u64, values: &[Option<f64>]) -> u8 {
        let slot = (tick % policy.period) as usize;
        self.streaks.resize_with(values.len(), Streak::default);
        let before = self.active;
        self.active = false;
        let mut opened = 0;
        for (i, (rule, &value)) in policy.rules.iter().zip(values).enumerate() {
            let reading = self.streaks[i].update(policy, rule, value, slot);
            self.active |= reading.active;
            if reading.transition == Some("opened") {
                opened |= 1 << i;
            }
        }
        self.rule_openings = opened;
        if before { 0 } else { opened }
    }
}

#[derive(Clone, Default, Serialize)]
pub(super) struct Coverage {
    pub unsupported_ticks: usize,
    supported_background_ticks: usize,
    supported_background_phases: usize,
    longest_supported_run: usize,
    pub full_budget_span: bool,
}

impl Coverage {
    // For the joint alert budget a quiet tick must have evidence for
    // every selected rule. A labeled outage can still earn a targeted hit.
    fn measure(
        policy: &Policy,
        span: u64,
        rows: impl Iterator<Item = (u64, bool, impl Iterator<Item = Option<f64>>)>,
    ) -> Self {
        let mut result = Self::default();
        let mut phases = vec![false; policy.period as usize];
        let mut run = 0;
        for (tick, background, readings) in rows {
            let supported = readings.flatten().count() == policy.rules.len();
            if !supported {
                result.unsupported_ticks += 1;
                run = 0;
                continue;
            }
            run += 1;
            result.longest_supported_run = result.longest_supported_run.max(run);
            if background {
                result.supported_background_ticks += 1;
                phases[(tick % policy.period) as usize] = true;
            }
        }
        result.supported_background_phases = phases.iter().filter(|&&v| v).count();
        result.full_budget_span = result.longest_supported_run as u64 >= span;
        result
    }
}

struct Fact {
    signal: Signal,
    supported: bool,
    breached: bool,
    opened: bool,
}

// A rule firing during an ongoing incident is useful evidence. Only an
// attributable new series opening earns credit against the miss budget.
#[derive(Serialize)]
pub(super) struct Outcome {
    #[serde(flatten)]
    pub label: Interval,
    supported_ticks: usize,
    first_breach: Option<u64>,
    first_rule_opening: Option<u64>,
    first_series_opening: Option<u64>,
    pub detected_at: Option<u64>,
}

impl Outcome {
    fn new(label: &Interval) -> Self {
        Self {
            label: *label,
            supported_ticks: 0,
            first_breach: None,
            first_rule_opening: None,
            first_series_opening: None,
            detected_at: None,
        }
    }

    fn observe(&mut self, tick: u64, opening: bool, facts: impl Iterator<Item = Fact>) -> bool {
        let mut supported = false;
        let mut attributable = false;
        for fact in facts.filter(|f| self.label.signal.is_none_or(|s| f.signal == s)) {
            supported |= fact.supported;
            if fact.breached {
                self.first_breach.get_or_insert(tick);
            }
            if fact.opened {
                self.first_rule_opening.get_or_insert(tick);
                attributable = true;
            }
        }
        self.supported_ticks += usize::from(supported);
        if opening {
            self.first_series_opening.get_or_insert(tick);
            if attributable && self.detected_at.is_none() {
                self.detected_at = Some(tick);
                return true;
            }
        }
        false
    }
}

#[derive(Default, Serialize)]
pub(super) struct Score {
    ticks: usize,
    matched: usize,
    pub missed: usize,
    delay_ticks: u64,
    pub unmatched_opens: usize,
    peak_unmatched_opens: usize,
    background_active_ticks: usize,
    pub background_ticks: usize,
    #[serde(flatten)]
    pub coverage: Coverage,
    review_ticks: usize,
    pub background_review_only_ticks: usize,
    pub cost: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sensitivity_cost: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reference_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    synthetic: Vec<Scenario>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub outcomes: Vec<Outcome>,
    pub blockers: Vec<&'static str>,
}

impl Score {
    fn high_activity(&self) -> bool {
        self.background_active_ticks * 10 > self.background_ticks
    }

    // Summarize the furthest observable step for every missed label. An
    // existing incident can absorb a new rule opening without a new alert.
    pub(super) fn diagnostics(&self) -> serde_json::Value {
        let mut no_support = vec![];
        let mut no_breach = vec![];
        let mut breach_only = vec![];
        let mut during_incident = vec![];
        for o in self.outcomes.iter().filter(|o| o.detected_at.is_none()) {
            let group = if o.first_rule_opening.is_some() {
                &mut during_incident
            } else if o.first_breach.is_some() {
                &mut breach_only
            } else if o.supported_ticks > 0 {
                &mut no_breach
            } else {
                &mut no_support
            };
            group.push(o.label.first);
        }
        serde_json::json!({
            "active_over_ten_percent": (self.background_ticks > 0).then(|| self.high_activity()),
            "misses": {
                "no_support": no_support,
                "no_breach": no_breach,
                "breach_without_rule_opening": breach_only,
                "rule_opened_during_incident": during_incident
            }
        })
    }

    fn record(
        &mut self,
        tick: u64,
        active: bool,
        opened: bool,
        event: Option<usize>,
        facts: impl Iterator<Item = Fact>,
        budget: &mut Rolling,
    ) {
        if event.is_none() {
            self.background_ticks += 1;
            self.background_active_ticks += usize::from(active);
        }
        if let Some(i) = event
            && self.outcomes[i].observe(tick, opened, facts)
        {
            self.matched += 1;
            self.missed -= 1;
            self.delay_ticks += tick - self.outcomes[i].label.first;
        } else if opened {
            self.unmatched_opens += 1;
            budget.unmatched.push_back(tick);
        }
        while budget
            .unmatched
            .front()
            .is_some_and(|&t| tick - t >= budget.span)
        {
            budget.unmatched.pop_front();
        }
        self.peak_unmatched_opens = self.peak_unmatched_opens.max(budget.unmatched.len());
    }

    fn totals(&mut self, max_opens: usize, max_misses: usize, c: Costs) {
        if self.peak_unmatched_opens > max_opens {
            self.blockers.push("interruption_budget_exceeded");
        }
        if self.missed > max_misses {
            self.blockers.push("miss_budget_exceeded");
        }
        if self.coverage.supported_background_ticks * 10 < self.background_ticks * 9
            || self.coverage.unsupported_ticks == self.ticks
        {
            self.blockers.push("insufficient_signal_coverage");
        }
        self.cost = c.miss * self.missed as f64
            + c.false_open * self.unmatched_opens as f64
            + c.late_tick * self.delay_ticks as f64
            + c.false_active_tick * self.background_active_ticks as f64;
    }

    // Replay held-out training residuals to avoid rewarding thresholds that
    // were quiet only by luck in a short tuning block. Never carry this state.
    pub fn penalize_background(
        &mut self,
        request: &Learn,
        policy: &Policy,
        start: u64,
        rows: &[Values],
    ) {
        let mut state = State::default();
        let mut cost = 0.;
        for (i, row) in rows.iter().enumerate() {
            if state.step(policy, start + i as u64, row) != 0 {
                cost += request.costs.false_open;
            }
            if state.active {
                cost += request.costs.false_active_tick;
            }
        }
        let penalty = cost * self.ticks as f64 / rows.len() as f64;
        self.cost += penalty;
        self.reference_penalty = Some(penalty);
    }

    pub fn eligible(&self) -> bool {
        self.blockers.is_empty()
    }
}

impl<'a> Block<'a> {
    pub fn new(
        p: &Policy,
        slots: &[Counts],
        windows: &[Window],
        labels: &'a [Interval],
        held_out: bool,
        budget_ticks: u64,
    ) -> Result<Self> {
        let first = windows[0].tick;
        let measure = |tick: u64, counts: &Counts| -> Result<Values> {
            let base = &slots[(tick % p.period) as usize];
            let e = compare_validated_layout(&p.layout, base, p.train, counts)?;
            Ok(p.rules
                .iter()
                .map(|r| r.signal.measure(&e, p.min_rows))
                .collect())
        };
        let mut rows = windows
            .iter()
            .map(|w| {
                Ok(Row {
                    actual: measure(w.tick, &w.counts)?,
                    trials: vec![],
                    incident: labels
                        .iter()
                        .position(|l| l.first <= w.tick && w.tick <= l.last),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let coverage = Coverage::measure(
            p,
            budget_ticks,
            rows.iter().enumerate().map(|(i, r)| {
                (
                    first + i as u64,
                    r.incident.is_none(),
                    r.actual.iter().copied(),
                )
            }),
        );
        let mut scenarios = vec![];
        for (rule_index, rule) in p.rules.iter().enumerate() {
            let signal = rule.signal;
            // Test different magnitudes and start positions on the later block.
            let shifts = match (signal, held_out) {
                (Signal::Volume, false) => [0.10, 0.25, 0.60],
                (Signal::Volume, true) => [0.12, 0.30, 0.65],
                (_, false) => [0.02, 0.05, 0.20],
                (_, true) => [0.03, 0.08, 0.25],
            };
            // A small change in a rare error rate can be consequential
            // well before a multi-point spike becomes visible.
            let small = match signal {
                Signal::Volume => 0.05,
                Signal::Shape => 0.01,
                _ => 0.005,
            } * if held_out { 1.5 } else { 1. };
            // Hold size fixed for a brief versus persistent fault. Persistence
            // rules alone can otherwise look good while missing all short spikes.
            for (change, duration) in [
                (small, 1),
                (small, 3),
                (shifts[0], 1),
                (shifts[0], 3),
                (shifts[1], 2),
                (shifts[2], 1),
            ] {
                let mut scenario = Scenario {
                    signal,
                    change,
                    duration,
                    tested: 0,
                    tested_phases: 0,
                    sensitivity_check: change == small,
                    skipped: 0,
                    missed: 0,
                    delay_ticks: 0,
                };
                // A regular stride can repeatedly hit the same weekday. Balance
                // trials within each phase, with both directions when possible.
                let period = p.period as usize;
                let mut starts = vec![Vec::new(); period];
                for (i, slice) in rows.windows(duration).enumerate() {
                    if slice.iter().all(|r| r.incident.is_none()) {
                        starts[i % period].push(i);
                    }
                }
                let mut variant = usize::from(held_out);
                for (phase, indices) in starts.iter().enumerate() {
                    // The safety veto uses the largest shift. Exercise every
                    // eligible start, including recovery after a real incident.
                    let n = if change == shifts[2] {
                        indices.len()
                    } else {
                        indices.len().min(2 * 6_usize.div_ceil(period))
                    };
                    let before = scenario.tested;
                    for k in 0..n {
                        // Stagger the selected cycle across successive phases.
                        let shift = (phase + usize::from(held_out)) % 2;
                        let i = indices[(2 * k + shift) * indices.len() / (2 * n)];
                        variant += 1;
                        // Alternating signs across starts can accidentally
                        // select only easy directions in oscillating data.
                        // Pair at the same tick, keeping the duration fixed.
                        let paired = matches!(signal, Signal::Shape | Signal::Volume);
                        let mut previous = None;
                        for direction in variant..=variant + usize::from(paired) {
                            let Some(fault) = windows[i..i + duration]
                                .iter()
                                .map(|w| perturb_counts(w, signal, change, direction))
                                .collect::<Option<Vec<_>>>()
                            else {
                                scenario.skipped += 1;
                                continue;
                            };
                            // A category dictionary may have just one feasible target.
                            if previous.as_ref() == Some(&fault) {
                                continue;
                            }
                            rows[i].trials.push(Trial {
                                rule: rule_index,
                                group: scenarios.len(),
                                changed: fault
                                    .iter()
                                    .enumerate()
                                    .map(|(k, c)| measure(windows[i + k].tick, c))
                                    .collect::<Result<_>>()?,
                            });
                            previous = Some(fault);
                            scenario.tested += 1;
                        }
                    }
                    scenario.tested_phases += usize::from(scenario.tested > before);
                }
                scenarios.push(scenario);
            }
        }
        Ok(Self {
            first,
            rows,
            labels,
            scenarios,
            coverage,
        })
    }

    pub fn background(&self, i: usize, rule: &crate::Rule, period: u64) -> Vec<f64> {
        self.rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.incident.is_none())
            .filter_map(|(j, r)| {
                r.actual[i].map(|v| v / rule.scale(((self.first + j as u64) % period) as usize))
            })
            .collect()
    }

    // An isolated failure in unreviewed tuning data can raise its own
    // threshold. Flag one example for the owner without inventing a label
    // or changing the policy, the budget or the later holdout.
    pub fn review_hint(
        &self,
        policy: &Policy,
        training: &[Values],
        noise: &[super::Noise],
    ) -> Option<serde_json::Value> {
        let mut state = State::default();
        let openings = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(i, row)| {
                (state.step(policy, self.first + i as u64, &row.actual) != 0).then_some(i)
            })
            .collect::<Vec<_>>();
        let mut hint = None;
        let mut best = 0.;
        let gap = policy.close_after as usize;
        for (j, rule) in policy.rules.iter().enumerate() {
            let Some(values) = self
                .rows
                .iter()
                .map(|r| r.actual[j])
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            let base = training
                .iter()
                .filter_map(|row| row[j])
                .fold(noise[j].median_row_fraction, f64::max);
            let (i, &value) = values
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))?;
            if value <= base {
                continue;
            }
            // The full excursion and a return to normal on both sides must
            // be visible. Never infer resolution across a missing tick.
            let Some(left) = values[..i].iter().rposition(|&v| v <= base) else {
                continue;
            };
            let Some(right) = values[i..].iter().position(|&v| v <= base) else {
                continue;
            };
            let first = left + 1;
            let last = i + right - 1;
            if openings
                .iter()
                .any(|&k| (first.saturating_sub(gap)..=last + gap).contains(&k))
            {
                continue;
            }
            let reference = values[..first]
                .iter()
                .chain(&values[last + 1..])
                .copied()
                .fold(base, f64::max);
            let ratio = value / reference;
            if ratio >= 2. && ratio > best {
                best = ratio;
                hint = Some(
                    serde_json::json!({"tick":self.first+i as u64,"signal":rule.signal,
                    "first":self.first+first as u64,"last":self.first+last as u64,
                    "value":value, "comparison_peak":reference, "ratio":ratio}),
                );
            }
        }
        hint
    }

    pub fn score(&self, request: &Learn, policy: &Policy, state: &mut State) -> Score {
        let mut score = Score {
            ticks: self.rows.len(),
            coverage: self.coverage.clone(),
            missed: self.labels.len(),
            outcomes: self.labels.iter().map(Outcome::new).collect(),
            synthetic: self.scenarios.clone(),
            ..Score::default()
        };
        state.rolling.span = request.budget_ticks;
        let mut before = Vec::new();
        let mut clean = State::default();
        let mut fault = State::default();
        for (i, row) in self.rows.iter().enumerate() {
            let tick = self.first + i as u64;
            // All trials have the same observed first step. For single-tick
            // faults only the targeted rule can earn a hit, and only if the
            // series was quiet before and after that step.
            if !row.trials.is_empty() {
                before.clone_from(&state.streaks);
            }
            let active = state.active;
            let opened = state.step(policy, tick, &row.actual);
            // All faults starting here share the same unmodified path.
            // A natural opening rules out credit at that tick or later.
            let longest = row
                .trials
                .iter()
                .map(|t| t.changed.len())
                .max()
                .unwrap_or(0);
            let quiet = if opened != 0 {
                0
            } else if longest > 1 {
                clean.streaks.clone_from(&state.streaks);
                clean.active = state.active;
                (1..longest)
                    .find(|&j| clean.step(policy, tick + j as u64, &self.rows[i + j].actual) != 0)
                    .unwrap_or(longest)
            } else {
                longest
            };
            for trial in &row.trials {
                let scenario = &mut score.synthetic[trial.group];
                let delay = if quiet == 0 {
                    None
                } else if trial.changed.len() == 1 {
                    let idx = trial.rule;
                    let mut rule_state = before.get(idx).cloned().unwrap_or_default();
                    (!active
                        && rule_state
                            .update(
                                policy,
                                &policy.rules[idx],
                                trial.changed[0][idx],
                                (tick % policy.period) as usize,
                            )
                            .active)
                        .then_some(0)
                } else {
                    fault.streaks.clone_from(&before);
                    fault.active = active;
                    let mut delay = None;
                    for (j, values) in trial.changed.iter().take(quiet).enumerate() {
                        let injected = fault.step(policy, tick + j as u64, values);
                        if injected != 0 {
                            if injected & (1 << trial.rule) != 0 {
                                delay = Some(j);
                            }
                            break;
                        }
                    }
                    delay
                };
                if let Some(d) = delay {
                    scenario.delay_ticks += d;
                } else {
                    scenario.missed += 1;
                }
            }
            let review = state.streaks.iter().any(Streak::breached);
            score.review_ticks += usize::from(review);
            score.background_review_only_ticks +=
                usize::from(row.incident.is_none() && !state.active && review);
            score.record(
                tick,
                state.active,
                opened != 0,
                row.incident,
                policy.rules.iter().enumerate().map(|(j, r)| Fact {
                    signal: r.signal,
                    supported: row.actual[j].is_some(),
                    breached: state.streaks[j].breached(),
                    opened: state.rule_openings & (1 << j) != 0,
                }),
                &mut state.rolling,
            );
        }
        score.totals(request.max_false_opens, request.max_misses, request.costs);
        if score.background_ticks < 8 {
            score.blockers.push("too_little_background");
        }
        if score.coverage.supported_background_ticks < 8
            || score.coverage.supported_background_phases < policy.period as usize
        {
            score.blockers.push("insufficient_seasonal_background");
        }
        if score.high_activity() {
            score
                .blockers
                .push("incident_active_over_ten_percent_of_background");
        }
        // Each signal needs a working challenge. Expose skipped and missed
        // trials separately. Synthetic recall is never a production estimate.
        for group in score.synthetic.chunk_by(|a, b| a.signal == b.signal) {
            if group.iter().all(|s| s.tested == 0) {
                score.blockers.push("untestable_signal");
                break;
            }
            if group
                .iter()
                .rev()
                .find(|s| s.tested > 0)
                .is_some_and(|s| s.missed * 5 > s.tested)
            {
                score
                    .blockers
                    .push("missed_over_twenty_percent_of_largest_testable_shifts");
                break;
            }
        }
        let c = request.costs;
        // More start times improve precision without giving the largest
        // faults more weight than smaller or longer scenarios.
        let mean_cost = |sensitivity| {
            let mut n = 0;
            let mut sum = 0.;
            for s in score
                .synthetic
                .iter()
                .filter(|s| s.sensitivity_check == sensitivity && s.tested > 0)
            {
                n += 1;
                sum += (c.miss * s.missed as f64 + c.late_tick * s.delay_ticks as f64)
                    / s.tested as f64;
            }
            (n > 0).then(|| sum / n as f64)
        };
        score.cost += mean_cost(false).unwrap_or_default();
        score.sensitivity_cost = mean_cost(true);
        score
    }
}
