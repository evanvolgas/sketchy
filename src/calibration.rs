//! Replay known incident intervals. Only *new* incident openings receive credit.
use crate::{Action, Monitor, Policy, Window};
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Interval {
    pub first: u64,
    pub last: u64,
    /// With a signal, only a fresh series opening caused by this rule can earn a hit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal: Option<crate::Signal>,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Costs {
    pub miss: f64,
    pub false_open: f64,
    pub late_tick: f64,
    pub false_active_tick: f64,
}
#[derive(Debug, Default, Serialize)]
pub struct Score {
    pub matched: u64,
    pub missed: u64,
    pub false_opens: u64,
    pub delay_ticks: u64,
    pub false_active_ticks: u64,
    pub unavailable_ticks: u64,
    pub scored_incident_ticks: u64,
    pub scored_background_ticks: u64,
    pub labeled_training_ticks: u64,
    pub candidate_ticks: u64,
    pub cost: f64,
}
/// Ticks outside the labels must be adjudicated clean, including benign changes.
/// One opening can match at most one event. Early and duplicate openings cost attention.
pub fn evaluate(
    policy: &Policy,
    windows: &[Window],
    labels: &[Interval],
    costs: Costs,
) -> Result<Score> {
    ensure!(
        costs.miss > 0.
            && costs.false_open > 0.
            && costs.false_active_tick >= 0.
            && costs.late_tick >= 0.,
        "invalid costs"
    );
    ensure!(!windows.is_empty(), "no observations");
    let begin = windows[0].tick;
    let end = windows[windows.len() - 1].tick;
    ensure!(end >= begin && end - begin < u64::MAX, "invalid horizon");
    ensure!(
        labels
            .iter()
            .all(|l| begin <= l.first && l.first <= l.last && l.last <= end)
            && labels.windows(2).all(|w| w[0].last < w[1].first),
        "labels must be in range, ordered and disjoint"
    );
    let mut monitor = Monitor::new(policy.clone())?;
    let mut result = Score::default();
    let mut next = 0;
    let mut matched = false;
    let mut prev = None;
    let mut active = false;
    let mut overlap_start = 0;
    for w in windows {
        let d = monitor.observe(w.clone())?;
        if let Some(last) = prev
            && d.gap
        {
            let gap = d.tick - last - 1;
            result.unavailable_ticks += gap;
            // An unobserved tick cannot resolve an existing incident.
            if active {
                let mut clean = gap;
                while overlap_start < labels.len() && labels[overlap_start].last <= last {
                    overlap_start += 1;
                }
                for label in labels[overlap_start..]
                    .iter()
                    .take_while(|l| l.first < d.tick)
                {
                    clean -= label.last.min(d.tick - 1) - label.first.max(last + 1) + 1;
                }
                result.false_active_ticks += clean;
            }
        }
        prev = Some(d.tick);
        active = d.incident;
        if d.evidence.is_none() || d.signals.iter().any(|s| s.value.is_none()) {
            result.unavailable_ticks += 1;
        }
        if d.status == "review" {
            result.candidate_ticks += 1;
        }
        while next < labels.len() && labels[next].last < d.tick {
            next += 1;
            matched = false;
        }
        let inside = next < labels.len() && labels[next].first <= d.tick;
        let expected = if inside { labels[next].signal } else { None };
        if inside && d.learning {
            result.labeled_training_ticks += 1;
        }
        if d.signals.iter().any(|s| {
            s.action == Action::Incident
                && s.value.is_some()
                && expected.is_none_or(|e| e == s.signal)
        }) {
            if inside {
                result.scored_incident_ticks += 1;
            } else {
                result.scored_background_ticks += 1;
            }
        }
        if d.transition.as_deref() == Some("opened") {
            let attributable = expected.is_none_or(|e| {
                d.signals
                    .iter()
                    .any(|s| s.signal == e && s.transition == Some("opened"))
            });
            if inside && !matched && attributable {
                result.matched += 1;
                result.delay_ticks += d.tick - labels[next].first;
                matched = true;
            } else {
                result.false_opens += 1;
            }
        }
        if d.incident && !inside {
            result.false_active_ticks += 1;
        }
    }
    result.missed = labels.len() as u64 - result.matched;
    result.cost = costs.miss * result.missed as f64
        + costs.false_open * result.false_opens as f64
        + costs.late_tick * result.delay_ticks as f64
        + costs.false_active_tick * result.false_active_ticks as f64;
    ensure!(result.cost.is_finite(), "invalid cost total");
    Ok(result)
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    pub candidates: Vec<Policy>,
    pub windows: Vec<Window>,
    /// Inclusive, chronological, non-overlapping known incidents. All other ticks are treated as clean.
    pub labels: Vec<Interval>,
    pub costs: Costs,
    /// Hard cap across this replay horizon.
    pub max_false_opens: u64,
    /// Hard cap across this replay horizon.
    pub max_misses: u64,
}
#[derive(Debug, Serialize)]
pub struct Ranking {
    pub scores: Vec<Score>,
    /// Zero-based index in candidates. None if no policy passes both budgets.
    pub selected: Option<usize>,
}
impl Calibration {
    pub fn run(&self) -> Result<Ranking> {
        ensure!(
            !self.labels.is_empty(),
            "positive examples required for selection"
        );
        ensure!(
            !self.candidates.is_empty() && self.candidates.len() <= 128,
            "expected 1..128 candidates"
        );
        ensure!(
            self.windows.len() <= 100_000 / self.candidates.len(),
            "too many policy-window evaluations"
        );
        ensure!(
            self.candidates
                .iter()
                .all(|p| p.training_contract() == self.candidates[0].training_contract()),
            "compare policies with the same training length, support, period and need for valid values"
        );
        let scores = self
            .candidates
            .iter()
            .map(|p| evaluate(p, &self.windows, &self.labels, self.costs))
            .collect::<Result<Vec<_>>>()?;
        let selected = scores
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.scored_incident_ticks > 0
                    && s.scored_background_ticks > 0
                    && s.labeled_training_ticks == 0
                    && s.false_opens <= self.max_false_opens
                    && s.missed <= self.max_misses
            })
            .min_by(|(_, a), (_, b)| {
                a.cost
                    .total_cmp(&b.cost)
                    .then(a.missed.cmp(&b.missed))
                    .then(a.false_opens.cmp(&b.false_opens))
            })
            .map(|(i, _)| i);
        Ok(Ranking { scores, selected })
    }
}
