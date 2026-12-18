//! Symmetric rate decomposition for one exhaustive partition of two windows.
//! See research/mix.md for the centering convention and insufficient support.
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Mix {
    /// Minimum trials per group in each window for within-group comparisons.
    pub min_trials: u64,
    pub reference: Period,
    pub current: Period,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Period {
    /// True only after verifying that this window is final.
    pub complete: bool,
    /// Enter independently verified population totals, including all groups.
    pub events: u64,
    pub trials: u64,
    /// Disjoint groups by a single stable segmentation. Omit absent groups.
    pub groups: Vec<Group>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Group {
    /// Stable opaque key. Use the same convention for both windows.
    pub id: String,
    pub events: u64,
    pub trials: u64,
}

#[derive(Serialize)]
pub struct Breakdown {
    pub reference_rate: f64,
    pub current_rate: f64,
    pub delta_pp: f64,
    pub within_pp: Option<f64>,
    pub mix_pp: Option<f64>,
    pub unresolved_pp: f64,
    /// Sum of absolute supported within-group contributions before cancellation.
    pub absolute_within_pp: Option<f64>,
    pub reference_coverage: f64,
    pub current_coverage: f64,
    /// All groups move strictly opposite the global rate. Unknown if any lack support.
    pub reversal: Option<bool>,
    pub groups: Vec<Contribution>,
}

#[derive(Serialize)]
pub struct Contribution {
    pub id: String,
    pub status: &'static str,
    pub reference: Option<Observation>,
    pub current: Option<Observation>,
    pub within_pp: Option<f64>,
    pub mix_pp: Option<f64>,
    pub unresolved_pp: f64,
}

#[derive(Serialize, Clone, Copy)]
pub struct Observation {
    pub trials: u64,
    pub events: u64,
    pub rate: f64,
    pub share: f64,
}

impl Period {
    fn checked(&self) -> Result<BTreeMap<&str, Observation>> {
        ensure!(self.complete, "incomplete population");
        ensure!(
            (1..=2048).contains(&self.groups.len()),
            "expected 1..2048 groups per window"
        );
        ensure!(
            (1..1 << 53).contains(&self.trials),
            "trials must be positive and below 2^53"
        );
        let mut groups = BTreeMap::new();
        let (mut events, mut trials) = (0_u128, 0_u128);
        for group in &self.groups {
            ensure!(
                !group.id.trim().is_empty() && group.id.len() <= 128,
                "invalid group ID"
            );
            ensure!(
                group.trials > 0 && group.events <= group.trials,
                "invalid group counts"
            );
            let cell = Observation {
                trials: group.trials,
                events: group.events,
                rate: group.events as f64 / group.trials as f64,
                share: group.trials as f64 / self.trials as f64,
            };
            ensure!(
                groups.insert(group.id.as_str(), cell).is_none(),
                "duplicate group ID"
            );
            events += group.events as u128;
            trials += group.trials as u128;
        }
        ensure!(
            events == self.events as u128 && trials == self.trials as u128,
            "group counts disagree with independent population totals"
        );
        Ok(groups)
    }
}

impl Contribution {
    fn magnitude(&self) -> f64 {
        self.within_pp
            .unwrap_or_default()
            .abs()
            .max(self.mix_pp.unwrap_or_default().abs())
            .max(self.unresolved_pp.abs())
    }
}

// Evaluate the sign exactly before floating point rounding near ties.
fn difference(events_a: u64, trials_a: u64, events_b: u64, trials_b: u64) -> i128 {
    events_b as i128 * trials_a as i128 - events_a as i128 * trials_b as i128
}

impl Mix {
    pub fn run(self) -> Result<Breakdown> {
        ensure!(self.min_trials > 0, "min_trials must be positive");
        let (a, b) = (&self.reference, &self.current);
        let (left, right) = (a.checked()?, b.checked()?);
        let reference_rate = a.events as f64 / a.trials as f64;
        let current_rate = b.events as f64 / b.trials as f64;
        let global = difference(a.events, a.trials, b.events, b.trials);
        let center = (reference_rate + current_rate) / 2.;
        let ids: BTreeSet<_> = left.keys().chain(right.keys()).copied().collect();
        let mut groups = Vec::with_capacity(ids.len());
        let (mut covered_a, mut covered_b) = (0_u64, 0_u64);
        let (mut within, mut absolute, mut mix, mut unresolved) = (0., 0., 0., 0.);
        let mut reversed = global != 0;
        for id in ids {
            let reference = left.get(id).copied();
            let current = right.get(id).copied();
            let mut row = Contribution {
                id: id.to_owned(),
                status: "supported",
                reference,
                current,
                within_pp: None,
                mix_pp: None,
                unresolved_pp: 0.,
            };
            if let (Some(x), Some(y)) = (reference, current)
                && x.trials.min(y.trials) >= self.min_trials
            {
                let change = difference(x.events, x.trials, y.events, y.trials);
                reversed &= change.signum() == -global.signum();
                let rate_delta = change as f64 / (x.trials as f64 * y.trials as f64);
                let w = 50. * (x.share + y.share) * rate_delta;
                let m = 100. * (y.share - x.share) * ((x.rate + y.rate) / 2. - center);
                row.within_pp = Some(w);
                row.mix_pp = Some(m);
                within += w;
                absolute += w.abs();
                mix += m;
                covered_a += x.trials;
                covered_b += y.trials;
            } else {
                row.status = match (reference, current) {
                    (None, _) => "new",
                    (_, None) => "lost",
                    _ => "sparse",
                };
                // A missing cell contributes zero mass, without imputing its rate.
                let mass = |x: Observation| x.share * (x.rate - center);
                row.unresolved_pp = 100. * (current.map_or(0., mass) - reference.map_or(0., mass));
                unresolved += row.unresolved_pp;
            }
            groups.push(row);
        }
        groups.sort_by(|x, y| {
            y.magnitude()
                .total_cmp(&x.magnitude())
                .then(x.id.cmp(&y.id))
        });
        let supported = covered_a > 0;
        Ok(Breakdown {
            reference_rate,
            current_rate,
            delta_pp: 100. * global as f64 / (a.trials as f64 * b.trials as f64),
            within_pp: supported.then_some(within),
            mix_pp: supported.then_some(mix),
            absolute_within_pp: supported.then_some(absolute),
            unresolved_pp: unresolved,
            reference_coverage: covered_a as f64 / a.trials as f64,
            current_coverage: covered_b as f64 / b.trials as f64,
            reversal: (covered_a == a.trials && covered_b == b.trials).then_some(reversed),
            groups,
        })
    }
}
