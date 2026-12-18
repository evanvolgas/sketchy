use crate::{Counts, Evidence, Layout, Window, compare};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, Eq, PartialEq, Hash, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Signal {
    Shape,
    Nulls,
    Invalid,
    Volume,
    Tail,
}
impl Signal {
    // Share measurements between live monitoring and automatic policy selection.
    pub(crate) fn measure(self, e: &Evidence, min_rows: u64) -> Option<f64> {
        match self {
            Self::Volume => e.volume.map(f64::abs),
            Self::Shape if e.current.valid() >= min_rows => e.shape,
            Self::Tail if e.current.valid() >= min_rows => e.tail,
            Self::Nulls if e.current.rows() >= min_rows => e.nulls,
            Self::Invalid if e.current.rows() >= min_rows => e.invalid,
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, Eq, PartialEq, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Review,
    Incident,
}
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub signal: Signal,
    pub threshold: f64,
    pub action: Action,
    /// An optional higher severity that opens immediately on a supported observation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub urgent_threshold: Option<f64>,
    /// Optional frozen multipliers indexed by tick modulo period.
    /// Apply to both the regular and urgent thresholds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub phase_scale: Vec<f64>,
}
impl Rule {
    pub(crate) fn scale(&self, slot: usize) -> f64 {
        self.phase_scale.get(slot).copied().unwrap_or(1.)
    }
}
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    pub series: String,
    pub layout: Layout,
    pub train: u64,
    pub min_rows: u64,
    pub period: u64,
    pub open_after: u64,
    pub close_after: u64,
    pub rules: Vec<Rule>,
}
impl Policy {
    pub(crate) fn training_contract(&self) -> (u64, u64, u64, bool) {
        let needs_values = self
            .rules
            .iter()
            .any(|r| matches!(r.signal, Signal::Tail | Signal::Shape));
        (self.train, self.period, self.min_rows, needs_values)
    }
    pub fn validate(&self) -> Result<()> {
        self.layout.validate()?;
        ensure!(!self.series.is_empty(), "empty series");
        ensure!(
            self.train > 0
                && self.min_rows > 0
                && self.open_after > 0
                && self.close_after > 0
                && (1..=10080).contains(&self.period),
            "invalid policy counts or period"
        );
        ensure!(!self.rules.is_empty(), "specify at least one rule");
        let mut seen = HashSet::new();
        for rule in &self.rules {
            ensure!(seen.insert(rule.signal), "duplicate signal");
            ensure!(
                rule.threshold.is_finite()
                    && rule.threshold > 0.
                    && (rule.signal == Signal::Volume || rule.threshold <= 1.),
                "invalid threshold"
            );
            ensure!(
                rule.signal != Signal::Tail || !self.layout.cuts.is_empty(),
                "tail requires numeric cuts"
            );
            let valid_scale = |&scale: &f64| {
                let largest = rule.urgent_threshold.unwrap_or(rule.threshold);
                (0.25..=4.).contains(&scale)
                    && rule.threshold * scale > 0.
                    && (largest * scale).is_finite()
                    && (rule.signal == Signal::Volume || largest <= 1. / scale)
            };
            ensure!(
                rule.phase_scale.is_empty()
                    || (rule.phase_scale.len() == self.period as usize
                        && rule.phase_scale.iter().all(valid_scale)),
                "expected one phase scale from 0.25 to 4 per slot with thresholds in range"
            );
            if let Some(urgent) = rule.urgent_threshold {
                ensure!(
                    rule.action == Action::Incident
                        && urgent.is_finite()
                        && urgent > rule.threshold
                        && (rule.signal == Signal::Volume || urgent <= 1.),
                    "urgent_threshold must exceed the incident threshold and be in range"
                );
            }
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct Reading {
    pub signal: Signal,
    pub action: Action,
    pub value: Option<f64>,
    pub threshold: f64,
    pub breached: bool,
    pub urgent: bool,
    pub transition: Option<&'static str>,
    pub consecutive: u64,
    pub active: bool,
}
#[derive(Debug, Serialize)]
pub struct Decision {
    pub tick: u64,
    pub status: String,
    pub incident: bool,
    pub transition: Option<String>,
    pub evidence: Option<Evidence>,
    pub signals: Vec<Reading>,
    pub gap: bool,
    pub slot: u64,
    pub trained: u64,
    pub valid_trained: Option<u64>,
    pub learning: bool,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Streak {
    breaches: u64,
    clear: u64,
    active: bool,
    urgent_seen: bool,
}
impl Streak {
    pub(crate) fn breached(&self) -> bool {
        self.breaches > 0
    }

    fn interrupt(&mut self) {
        self.breaches = 0;
        self.clear = 0;
    }
    #[inline]
    pub(crate) fn update(
        &mut self,
        policy: &Policy,
        rule: &Rule,
        value: Option<f64>,
        slot: usize,
    ) -> Reading {
        let was_active = self.active;
        // Allow relative rounding error at the threshold. An absolute
        // epsilon could make one row count as two in a very large window.
        let meets = |limit: f64| {
            value.is_some_and(|x| x > 0. && (x >= limit || limit - x <= 4. * f64::EPSILON * limit))
        };
        let scale = rule.scale(slot);
        let threshold = rule.threshold * scale;
        let breached = meets(threshold);
        let urgent = rule.urgent_threshold.is_some_and(|u| meets(u * scale));
        if breached {
            self.breaches = self.breaches.saturating_add(1);
            self.clear = 0;
            if rule.action == Action::Incident && (urgent || self.breaches >= policy.open_after) {
                self.active = true;
            }
        } else if value.is_some() && !meets(0.8 * threshold) {
            self.breaches = 0;
            self.clear = self.clear.saturating_add(1);
            if self.clear >= policy.close_after {
                self.active = false;
            }
        } else {
            self.interrupt();
        }
        let transition = match (was_active, self.active) {
            (false, true) => Some("opened"),
            (true, false) => Some("resolved"),
            (true, true) if urgent && !self.urgent_seen => Some("escalated"),
            _ => None,
        };
        self.urgent_seen = self.active && (self.urgent_seen || urgent);
        Reading {
            signal: rule.signal,
            action: rule.action,
            value,
            threshold,
            breached,
            urgent,
            transition,
            consecutive: self.breaches,
            active: self.active,
        }
    }
}
#[derive(Debug)]
pub struct Monitor {
    policy: Policy,
    slots: HashMap<u64, (u64, Counts)>,
    distributions: HashMap<u64, (u64, Counts)>,
    last: Option<u64>,
    pub(crate) streaks: Vec<Streak>,
}
impl Monitor {
    pub fn new(policy: Policy) -> Result<Self> {
        policy.validate()?;
        Ok(Self {
            streaks: policy.rules.iter().map(|_| Streak::default()).collect(),
            policy,
            slots: HashMap::new(),
            distributions: HashMap::new(),
            last: None,
        })
    }

    /// Restore a fully trained, fixed reference. Start a new observation streak.
    pub(crate) fn from_reference(policy: Policy, slots: Vec<Counts>, last: u64) -> Result<Self> {
        let mut monitor = Self::new(policy)?;
        let p = &monitor.policy;
        ensure!(
            slots.len() as u64 == p.period,
            "incomplete seasonal reference"
        );
        let required = p
            .min_rows
            .checked_mul(p.train)
            .ok_or_else(|| anyhow::anyhow!("reference support overflow"))?;
        let distributions = p.training_contract().3;
        for (slot, counts) in slots.into_iter().enumerate() {
            counts.validate(&p.layout)?;
            ensure!(counts.rows() >= required, "insufficient reference rows");
            if distributions {
                ensure!(
                    counts.valid() >= required,
                    "insufficient valid reference rows"
                );
                monitor
                    .distributions
                    .insert(slot as u64, (p.train, counts.clone()));
            }
            monitor.slots.insert(slot as u64, (p.train, counts));
        }
        monitor.last = Some(last);
        Ok(monitor)
    }

    pub fn observe(&mut self, window: Window) -> Result<Decision> {
        let p = &self.policy;
        let tick = window.tick;
        ensure!(
            window.series == p.series && window.layout == p.layout,
            "series or layout mismatch"
        );
        ensure!(
            self.last.is_none_or(|t| tick > t),
            "ticks must strictly increase"
        );
        let now = window.counts;
        now.validate(&p.layout)?;
        let gap = self.last.is_some_and(|t| tick - t > 1);
        let slot = tick % p.period;
        let before = self.streaks.iter().any(|s| s.active);
        let mut evidence = None;
        let mut trained = self.slots.get(&slot).map_or(0, |s| s.0);
        // Keep a distinct valid-value baseline. Sparse values must never block
        // row-count, missingness or parse-failure monitoring.
        let distribution = self.distributions.get(&slot);
        let mut valid_trained = distribution.map_or(0, |s| s.0);
        let need_values = p.training_contract().3;
        let learn_distribution =
            need_values && window.complete && valid_trained < p.train && now.valid() >= p.min_rows;
        let pending = if learn_distribution {
            Some(match distribution {
                Some((_, base)) => base.merge(&now, &p.layout)?,
                None => now.clone(),
            })
        } else {
            None
        };
        let mut status = if !window.complete {
            "incomplete"
        } else if trained < p.train {
            if now.rows() < p.min_rows {
                "insufficient"
            } else {
                let merged = match self.slots.get(&slot) {
                    None => now,
                    Some((_, counts)) => counts.merge(&now, &p.layout)?,
                };
                trained += 1;
                self.slots.insert(slot, (trained, merged));
                "training"
            }
        } else {
            let base = &self.slots[&slot].1;
            let mut e = compare(&p.layout, base, trained, &now)?;
            if need_values && valid_trained < p.train {
                e.shape = None;
                e.shape_upper_bound = None;
                e.refine_bin = None;
                e.tail = None;
                e.peak_bin = None;
                e.largest_change = None;
            } else if let Some((_, dist)) = distribution
                && dist != base
            {
                let valid = compare(&p.layout, dist, valid_trained, &now)?;
                e.shape = valid.shape;
                e.shape_upper_bound = valid.shape_upper_bound;
                e.refine_bin = valid.refine_bin;
                e.tail = valid.tail;
                e.peak_bin = valid.peak_bin;
                e.largest_change = valid.largest_change;
                e.distribution_reference = Some(valid.reference);
            }
            evidence = Some(e);
            "observed"
        };
        let learning = status == "training" || learn_distribution;
        if let Some(counts) = pending {
            valid_trained += 1;
            self.distributions.insert(slot, (valid_trained, counts));
        }
        self.last = Some(tick);
        if gap || evidence.is_none() {
            for streak in &mut self.streaks {
                streak.interrupt();
            }
        }
        let mut signals = Vec::new();
        if let Some(e) = &evidence {
            for (streak, rule) in self.streaks.iter_mut().zip(&p.rules) {
                let value = rule.signal.measure(e, p.min_rows);
                signals.push(streak.update(p, rule, value, slot as usize));
            }
            status = if signals.iter().any(|s| s.breached) {
                "review"
            } else if signals.iter().any(|s| s.value.is_none()) {
                "insufficient"
            } else {
                "within_limits"
            };
        }
        let incident = self.streaks.iter().any(|s| s.active);
        let transition = match (before, incident) {
            (false, true) => Some("opened".into()),
            (true, false) => Some("resolved".into()),
            _ => None,
        };
        Ok(Decision {
            tick,
            status: status.into(),
            incident,
            transition,
            evidence,
            signals,
            gap,
            slot,
            trained,
            learning,
            valid_trained: need_values.then_some(valid_trained),
        })
    }
}
