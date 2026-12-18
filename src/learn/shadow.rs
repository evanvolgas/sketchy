//! Resume streaks without changing training counts. The digest detects mixed
//! policies and references. Callers must authenticate their own checkpoints.
use crate::{Counts, Decision, Monitor, Policy, Window, monitor::Streak, wap::digest};
use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    /// Training counts ordered by tick modulo period.
    pub(super) slots: Vec<Counts>,
    /// Detection state in policy rule order after the last processed tick.
    streaks: Vec<Streak>,
    pub(super) through_tick: u64,
    digest: String,
}

fn fingerprint(
    policy: &Policy,
    slots: &[Counts],
    streaks: &[Streak],
    through_tick: u64,
) -> Result<String> {
    digest(("sketchy-reference-v2", policy, slots, streaks, through_tick))
}

impl Reference {
    pub(super) fn restore(&self, policy: &Policy) -> Result<Monitor> {
        let n = training_len(policy)?;
        ensure!(
            self.through_tick >= n as u64 - 1
                && self.streaks.len() == policy.rules.len()
                && self.slots.len() == policy.period as usize
                && self
                    .slots
                    .iter()
                    .all(|s| s.bins.len() == policy.layout.width()),
            "invalid reference"
        );
        ensure!(
            self.digest == fingerprint(policy, &self.slots, &self.streaks, self.through_tick)?,
            "policy or reference changed"
        );
        let mut monitor =
            Monitor::from_reference(policy.clone(), self.slots.clone(), self.through_tick)?;
        monitor.streaks.clone_from(&self.streaks);
        Ok(monitor)
    }

    pub(super) fn advance(
        &mut self,
        policy: &Policy,
        streaks: Vec<Streak>,
        through_tick: u64,
    ) -> Result<()> {
        ensure!(
            through_tick >= self.through_tick && streaks.len() == policy.rules.len(),
            "invalid checkpoint state"
        );
        self.digest = fingerprint(policy, &self.slots, &streaks, through_tick)?;
        self.streaks = streaks;
        self.through_tick = through_tick;
        Ok(())
    }
}

fn training_len(policy: &Policy) -> Result<usize> {
    policy.validate()?;
    let n = policy.train.saturating_mul(policy.period);
    ensure!(
        policy.period <= 168
            && policy.train >= 6
            && (20..=2048).contains(&n)
            && n as usize * policy.layout.width() <= 100_000,
        "training size outside limits"
    );
    Ok(n as usize)
}

pub(super) fn freeze(policy: &Policy, training: &[Window], through_tick: u64) -> Result<Reference> {
    ensure!(
        training.len() == training_len(policy)?,
        "expected full training cycles"
    );
    ensure!(
        training.last().is_some_and(|w| w.tick <= through_tick)
            && training
                .windows(2)
                .all(|p| p[0].tick.checked_add(1) == Some(p[1].tick)),
        "training ticks must be consecutive and end by through_tick"
    );
    let mut slots = vec![Counts::empty(&policy.layout); policy.period as usize];
    let needs_valid = policy.training_contract().3;
    for w in training {
        ensure!(
            w.complete && w.series == policy.series && w.layout == policy.layout,
            "incomplete or incompatible training window"
        );
        let slot = &mut slots[(w.tick % policy.period) as usize];
        *slot = slot.merge(&w.counts, &policy.layout)?;
        let support = if needs_valid {
            w.counts.valid()
        } else {
            w.counts.rows()
        };
        ensure!(support >= policy.min_rows, "insufficient training support");
    }
    let streaks = vec![Streak::default(); policy.rules.len()];
    Ok(Reference {
        digest: fingerprint(policy, &slots, &streaks, through_tick)?,
        slots,
        streaks,
        through_tick,
    })
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Shadow {
    pub(super) policy: Policy,
    pub(super) reference: Reference,
    /// Continue immediately after reference.through_tick. Mark missing ticks incomplete.
    pub(super) windows: Vec<Window>,
    /// Optional retrospective score for this fully reviewed batch only.
    pub(super) feedback: Option<super::replay::Feedback>,
}

#[derive(Serialize)]
pub(super) struct Report {
    shadow_only: bool,
    pub(super) openings: usize,
    latest_status: String,
    incident: bool,
    pub(super) decisions: Vec<Decision>,
    pub(super) next_reference: Reference,
    #[serde(skip_serializing_if = "Option::is_none")]
    review: Option<super::replay::Score>,
}

impl Shadow {
    pub fn run(self) -> Result<impl Serialize> {
        self.score()
    }

    pub(super) fn score(self) -> Result<Report> {
        let Self {
            policy,
            mut reference,
            windows,
            feedback,
        } = self;
        ensure!(
            (1..=2048).contains(&windows.len()) && windows.len() * policy.layout.width() <= 100_000,
            "shadow size outside limits"
        );
        let mut last = reference.through_tick;
        let mut monitor = reference.restore(&policy)?;
        let mut decisions = Vec::with_capacity(windows.len());
        for w in windows {
            ensure!(
                last.checked_add(1) == Some(w.tick),
                "include every tick after through_tick, using complete=false for gaps"
            );
            last = w.tick;
            decisions.push(monitor.observe(w)?);
        }
        reference.advance(&policy, monitor.streaks, last)?;
        let latest = decisions.last().context("empty shadow history")?;
        Ok(Report {
            shadow_only: true,
            openings: decisions
                .iter()
                .filter(|d| d.transition.as_deref() == Some("opened"))
                .count(),
            latest_status: latest.status.clone(),
            incident: latest.incident,
            next_reference: reference,
            review: feedback
                .map(|f| {
                    f.review(
                        &policy,
                        &decisions
                            .iter()
                            .map(super::replay::Entry::from)
                            .collect::<Vec<_>>(),
                    )
                })
                .transpose()?,
            decisions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Action, Layout, Rule, Signal};
    use serde_json::{from_value, json, to_value};

    fn policy() -> Policy {
        Policy {
            series: "orders".into(),
            layout: Layout {
                column: "price".into(),
                cuts: vec![10.],
                levels: vec![],
            },
            period: 2,
            train: 12,
            min_rows: 100,
            open_after: 2,
            close_after: 2,
            rules: vec![Rule {
                signal: Signal::Shape,
                action: Action::Incident,
                threshold: 0.2,
                urgent_threshold: None,
                phase_scale: vec![],
            }],
        }
    }

    fn window(tick: u64) -> Window {
        let p = policy();
        Window {
            series: p.series,
            layout: p.layout,
            tick,
            complete: true,
            counts: Counts {
                bins: if tick % 2 == 1 {
                    vec![80, 20]
                } else {
                    vec![10, 90]
                },
                nulls: 0,
                invalid: 0,
            },
        }
    }

    fn reference() -> Reference {
        freeze(&policy(), &(1..=24).map(window).collect::<Vec<_>>(), 48).unwrap()
    }

    #[test]
    fn replays_from_the_holdout_with_frozen_slot_order() {
        let mut windows: Vec<_> = (49..=52).map(window).collect();
        windows[1].counts.bins.reverse();
        windows[2].counts.bins.reverse();
        windows[3].complete = false;
        let request = json!({"policy":policy(),"reference":reference(),"windows":windows});
        let result = to_value(from_value::<Shadow>(request).unwrap().run().unwrap()).unwrap();
        assert_eq!(result["decisions"][0]["status"], "within_limits");
        assert_eq!(result["decisions"][2]["transition"], "opened");
        assert_eq!(result["openings"], 1);
        assert_eq!(result["incident"], true);
        assert_eq!(result["latest_status"], "incomplete");
        assert_eq!(result["shadow_only"], true);
    }

    #[test]
    fn resuming_every_tick_matches_one_pass_through_open_escalation_gap_and_recovery() {
        let mut p = policy();
        p.rules[0].urgent_threshold = Some(0.6);
        let mut checkpoint = freeze(&p, &(1..=24).map(window).collect::<Vec<_>>(), 48).unwrap();
        let mut windows: Vec<_> = (49..=55).map(window).collect();
        windows[0].counts.bins = vec![50, 50];
        windows[1].counts.bins = vec![40, 60];
        windows[2].counts.bins.reverse();
        windows[3].counts.bins.reverse();
        windows[4].complete = false;
        let run = |reference, windows| {
            let s = Shadow {
                policy: p.clone(),
                feedback: None,
                reference,
                windows,
            };
            to_value(s.run().unwrap()).unwrap()
        };
        let whole = run(checkpoint.clone(), windows.clone());
        assert_eq!(whole["decisions"][1]["transition"], "opened");
        assert_eq!(
            whole["decisions"][2]["signals"][0]["transition"],
            "escalated"
        );
        assert_eq!(whole["decisions"][6]["transition"], "resolved");
        let mut openings = 0;
        for (i, w) in windows.into_iter().enumerate() {
            let chunk = run(checkpoint, vec![w]);
            assert_eq!(chunk["decisions"][0], whole["decisions"][i]);
            openings += chunk["openings"].as_u64().unwrap();
            checkpoint = from_value(chunk["next_reference"].clone()).unwrap();
        }
        assert_eq!(openings, 1);
        assert_eq!(checkpoint.through_tick, 55);
        assert_eq!(checkpoint.slots, reference().slots);
        assert_eq!(to_value(checkpoint).unwrap(), whole["next_reference"]);
    }

    #[test]
    fn refuses_mixed_evidence_or_discontinuous_shadow_replay() {
        let request = || Shadow {
            policy: policy(),
            feedback: None,
            reference: reference(),
            windows: vec![window(49)],
        };
        let mut s = request();
        s.policy.rules[0].threshold = 0.3;
        assert!(s.run().is_err());
        let mut s = request();
        s.reference.slots.swap(0, 1);
        assert!(s.run().is_err());
        let mut s = request();
        s.reference.through_tick = 47;
        s.windows[0].tick = 48;
        assert!(s.run().is_err());
        let mut s = request();
        let mut changed = to_value(s.reference).unwrap();
        changed["streaks"][0]["breaches"] = json!(1);
        s.reference = from_value(changed).unwrap();
        assert!(s.run().is_err());
        let mut s = request();
        s.reference.streaks.clear();
        assert!(s.run().is_err());
        for windows in [
            vec![],
            vec![window(50)],
            vec![window(49), window(51)],
            vec![window(49); 2049],
        ] {
            assert!(
                Shadow {
                    windows,
                    ..request()
                }
                .run()
                .is_err()
            );
        }
    }

    #[test]
    fn validates_each_training_window_before_pooling() {
        let mut windows: Vec<_> = (1..=24).map(window).collect();
        let mut p = policy();
        assert!(freeze(&p, &windows[1..], 48).is_err());
        windows[1].counts.bins[0] -= 1;
        windows[1].counts.nulls = 1;
        assert!(freeze(&p, &windows, 48).is_err());
        p.rules[0].signal = Signal::Nulls;
        assert!(freeze(&p, &windows, 48).is_ok());
        windows[2].complete = false;
        assert!(freeze(&p, &windows, 48).is_err());
    }
}
