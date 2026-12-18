//! Retrospective comparison only. Both checkpoints must precede the same
//! reviewed observations. No thresholds are fitted or adopted here.
use super::{
    Shadow,
    replay::{Entry, Feedback},
    shadow::Reference,
};
use crate::{Policy, Window};
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Arm {
    policy: Policy,
    reference: Reference,
}

impl Arm {
    fn observe(self, windows: Vec<Window>) -> Result<(Policy, Vec<Entry>, Reference)> {
        let report = Shadow {
            policy: self.policy.clone(),
            reference: self.reference,
            windows,
            feedback: None,
        }
        .score()?;
        Ok((
            self.policy,
            report.decisions.iter().map(Entry::from).collect(),
            report.next_reference,
        ))
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Trial {
    current: Arm,
    candidate: Arm,
    /// A single shared continuation, immediately after both checkpoints.
    windows: Vec<Window>,
    /// Fully adjudicated incidents and one common interruption budget and cost model.
    feedback: Feedback,
}

impl Trial {
    pub fn run(self) -> Result<Value> {
        ensure!(
            self.current.reference.through_tick == self.candidate.reference.through_tick,
            "advance the older checkpoint through the same tick first"
        );
        ensure!(
            (1..=2048).contains(&self.windows.len()),
            "expected 1..2048 reviewed windows"
        );
        let (a, observations, current) = self.current.observe(self.windows.clone())?;
        let (b, alternate, candidate) = self.candidate.observe(self.windows)?;
        let mut result = compare(&self.feedback, &a, &observations, &b, &alternate)?;
        result["next_references"] = json!({"current":current,"candidate":candidate});
        Ok(result)
    }
}

// Limit the comparison to owner-confirmed clean ticks where both policies
// had every reading. Active incidents and review status can overlap.
#[derive(Default, Serialize)]
struct CleanTime {
    quiet: usize,
    active_only: usize,
    review_only: usize,
    overlap: usize,
}

impl CleanTime {
    fn observe(&mut self, d: &Entry) {
        match (d.incident, d.status == "review") {
            (true, true) => self.overlap += 1,
            (true, false) => self.active_only += 1,
            (false, true) => self.review_only += 1,
            (false, false) => self.quiet += 1,
        }
    }
}

pub(super) fn compare(
    feedback: &Feedback,
    a: &Policy,
    observations: &[Entry],
    b: &Policy,
    alternate: &[Entry],
) -> Result<Value> {
    ensure!(
        a.series == b.series
            && a.layout == b.layout
            && a.rules.len() == b.rules.len()
            && a.rules.iter().all(|r| b
                .rules
                .iter()
                .any(|s| r.signal == s.signal && r.action == s.action)),
        "compare the same series, layout and monitored signals"
    );
    ensure!(
        !observations.is_empty()
            && observations.len() == alternate.len()
            && observations
                .iter()
                .zip(alternate)
                .all(|(x, y)| x.tick == y.tick),
        "comparison requires exactly aligned ticks"
    );
    let current = feedback.review(a, observations)?;
    let candidate = feedback.review(b, alternate)?;
    let mut gained = vec![];
    let mut lost = vec![];
    let mut earlier = vec![];
    let mut later = vec![];
    for (old, new) in current.outcomes.iter().zip(&candidate.outcomes) {
        let tick = old.label.first;
        match (old.detected_at, new.detected_at) {
            (Some(_), None) => lost.push(tick),
            (None, Some(_)) => gained.push(tick),
            (Some(x), Some(y)) if y > x => later.push(tick),
            (Some(x), Some(y)) if y < x => earlier.push(tick),
            _ => {}
        }
    }
    let mut old = CleanTime::default();
    let mut new = CleanTime::default();
    let mut joint = 0;
    let mut phases_a = vec![false; a.period as usize];
    let mut phases_b = vec![false; b.period as usize];
    for (x, y) in observations.iter().zip(alternate) {
        let next = feedback.incidents.partition_point(|l| l.last < x.tick);
        if feedback
            .incidents
            .get(next)
            .is_some_and(|l| l.first <= x.tick)
            || !x.supported(a)
            || !y.supported(b)
        {
            continue;
        }
        joint += 1;
        phases_a[(x.tick % a.period) as usize] = true;
        phases_b[(x.tick % b.period) as usize] = true;
        old.observe(x);
        new.observe(y);
    }
    let mut limits = vec![];
    if feedback.incidents.is_empty() {
        limits.push("no_reviewed_failures");
    }
    if current.background_ticks == 0 {
        limits.push("no_clean_windows");
    }
    if !current.coverage.full_budget_span || !candidate.coverage.full_budget_span {
        limits.push("no_full_supported_budget_span");
    }
    if current.coverage.unsupported_ticks > 0 || candidate.coverage.unsupported_ticks > 0 {
        limits.push("unsupported_ticks");
    }
    if joint < feedback.budget_ticks {
        limits.push("too_few_supported_clean_ticks");
    }
    if phases_a.contains(&false) || phases_b.contains(&false) {
        limits.push("incomplete_clean_cycle");
    }
    Ok(json!({
        "shadow_only":true,"series":a.series,"first":observations[0].tick,"last":observations.last().unwrap().tick,
        "current":current,"candidate":candidate,
        "budget":{"budget_ticks":feedback.budget_ticks,"max_false_opens":feedback.max_false_opens,"max_misses":feedback.max_misses},
        "costs":feedback.costs,
        "cost_change":candidate.cost-current.cost,
        "review_diagnostics":{"current":current.diagnostics(),"candidate":candidate.diagnostics()},
        "unmatched_open_change":candidate.unmatched_opens as i64-current.unmatched_opens as i64,
        "incident_changes":{"newly_detected":gained,"newly_missed":lost,"earlier":earlier,"later":later},
        "clean_time":{"owner_clean":current.background_ticks,"joint_supported":joint,
            "current":old, "candidate":new,"quiet_change":new.quiet as i64-old.quiet as i64},
        "evidence_limits":limits,
    }))
}
