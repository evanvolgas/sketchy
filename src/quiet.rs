//! Audit missed problems on a finite, frozen timeline. Sample actual decisions,
//! never assuming the unreviewed part of the schedule was healthy.
use crate::wap::digest;
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuietAudit {
    series: String,
    /// Immutable identifier of the policy and data under review.
    policy_id: String,
    first_tick: u64,
    /// One character per scheduled tick, in order. 0 quiet, 1 review, ? unscored.
    outcomes: String,
    /// Fix before drawing. At most 2048 and no more than the number of quiet ticks.
    sample_size: usize,
    /// Include unscored ticks in the missed-harm population. Sample each
    /// nonempty group at least once, at most 2048 draws in total.
    unscored_sample_size: Option<usize>,
    draw: Option<Draw>,
    review: Option<Review>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Draw {
    plan_id: String,
    /// 32 independent random bytes as 64 lowercase hexadecimal characters.
    seed: String,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Review {
    sample_id: String,
    /// Sampled ticks independently confirmed harmful.
    harmful: Vec<u64>,
    /// Sampled ticks independently confirmed acceptable. Leave unknowns out.
    cleared: Vec<u64>,
    /// Expanded mode only. One label per flagged tick in order, 1 harmful,
    /// 0 cleared, ? unknown. Unknown flags prevent performance estimates.
    flagged_labels: Option<String>,
}

// Hypergeometric CDF. Start at a mode and walk outwards by adjacent
// probability ratios. No factorials, cancellation, or tiny initial mass.
fn cdf(pop: usize, bad: usize, n: usize, x: usize) -> f64 {
    let good = pop - bad;
    let mode = (n + 1) * (bad + 1) / (pop + 2);
    let mut total = 1.;
    let mut left = if mode <= x { 1. } else { 0. };
    let mut weight = 1.;
    for i in (n.saturating_sub(good) + 1..=mode).rev() {
        weight *= (i * (good + i - n)) as f64 / ((bad + 1 - i) * (n + 1 - i)) as f64;
        total += weight;
        if i - 1 <= x {
            left += weight;
        }
    }
    weight = 1.;
    for i in mode..n.min(bad) {
        weight *= ((bad - i) * (n - i)) as f64 / ((i + 1) * (good + i + 1 - n)) as f64;
        total += weight;
        if i < x {
            left += weight;
        }
    }
    left / total
}

// Retain the largest population count consistent with the lower tail.
// Include numerical near ties on the conservative side.
fn upper(pop: usize, n: usize, x: usize, tail: f64) -> usize {
    let (mut lo, mut hi) = (x, pop - n + x);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if cdf(pop, mid, n, x) >= tail - 1e-10 {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

// A zero-size draw is valid only for an empty group. Census counts
// contribute no sampling uncertainty to the simultaneous upper bound.
#[derive(Clone, Copy)]
struct Group {
    size: usize,
    draws: usize,
}

impl Group {
    fn valid(self) -> bool {
        self.draws <= self.size && (self.size == 0 || self.draws > 0)
    }

    fn estimate(self, hits: usize) -> f64 {
        hits as f64 * self.size as f64 / self.draws.max(1) as f64
    }
}

fn missed_upper(groups: [Group; 2], hits: [usize; 2]) -> usize {
    let uncertain = groups.iter().filter(|g| g.draws < g.size).count();
    let tail = 0.05 / uncertain.max(1) as f64;
    groups
        .into_iter()
        .zip(hits)
        .map(|(g, x)| upper(g.size, g.draws, x, tail))
        .sum()
}

fn ratio(part: usize, total: usize) -> Option<f64> {
    (total > 0).then(|| part as f64 / total as f64)
}

impl QuietAudit {
    pub fn run(self) -> Result<Value> {
        ensure!(
            [&self.series, &self.policy_id]
                .iter()
                .all(|s| !s.trim().is_empty() && s.len() <= 256),
            "supply series and policy_id up to 256 bytes each"
        );
        let length = self.outcomes.len();
        ensure!(
            (1..=100_000).contains(&length)
                && self.first_tick.checked_add((length - 1) as u64).is_some()
                && self
                    .outcomes
                    .bytes()
                    .all(|b| matches!(b, b'0' | b'1' | b'?')),
            "supply 1..100000 consecutive decisions using 0, 1 or ?"
        );
        let quiet = self.outcomes.matches('0').count();
        let unscored = self.outcomes.matches('?').count();
        let flags = length - quiet - unscored;
        let n = self.sample_size;
        let expanded = self.unscored_sample_size.is_some();
        let extra = self.unscored_sample_size.unwrap_or(0);
        let groups = [
            Group {
                size: quiet,
                draws: n,
            },
            Group {
                size: if expanded { unscored } else { 0 },
                draws: extra,
            },
        ];
        ensure!(
            groups.iter().all(|g| g.valid()) && (1..=2048).contains(&n.saturating_add(extra)),
            "sample each included nonempty group without replacement, 1..2048 ticks total"
        );
        let original = digest((
            "quiet-audit-v1",
            &self.series,
            &self.policy_id,
            self.first_tick,
            &self.outcomes,
            n,
        ))?;
        let plan = if expanded {
            digest(("stratified-audit-v1", original, extra))?
        } else {
            original
        };
        let mut report = json!({"status":"planned","plan_id":plan,"quiet":quiet,
            "unscored":unscored,"reviews":flags,
            "sample_size":n,"series":self.series,"policy_id":self.policy_id,"first_tick":self.first_tick,
            "scope":"Harmful quiet ticks on this timeline only. Requires one independent random draw and accurate labels. No inference about unscored ticks, future windows or incident recall."});
        if expanded {
            report["unscored_sample_size"] = json!(extra);
            report["scope"] = json!(
                "Harmful ticks on this fixed schedule. Requires one random draw per group, accurate labels and review of every flag. No inference about distinct incidents or future windows."
            );
        }
        let Some(draw) = self.draw else {
            ensure!(self.review.is_none(), "a review requires the original draw");
            let key = if expanded {
                "if_none_found_missed_upper_95"
            } else {
                "if_none_found_upper_95"
            };
            report[key] = json!(missed_upper(groups, [0, 0]));
            return Ok(report);
        };
        ensure!(draw.plan_id == plan, "different sampling plan");
        ensure!(
            draw.seed.len() == 64
                && draw
                    .seed
                    .bytes()
                    .all(|b| matches!(b,b'0'..=b'9'|b'a'..=b'f')),
            "seed must be 64 lowercase hex characters"
        );
        // Assign a seeded random priority to every eligible tick. The same
        // plan and draw reproduce a sample regardless of label order.
        let hash = Sha256::new()
            .chain_update(plan.as_bytes())
            .chain_update(draw.seed.as_bytes());
        let mut ticks = BTreeSet::new();
        for (marker, size) in [('0', n), ('?', extra)] {
            if size == 0 {
                continue;
            }
            let mut ranked = self
                .outcomes
                .match_indices(marker)
                .map(|(index, _)| {
                    let tick = self.first_tick + index as u64;
                    (
                        hash.clone().chain_update(tick.to_be_bytes()).finalize(),
                        tick,
                    )
                })
                .collect::<Vec<_>>();
            ranked.select_nth_unstable(size - 1);
            ticks.extend(ranked[..size].iter().map(|r| r.1));
        }
        let id = digest(("quiet-sample-v1", plan, draw.seed, &ticks))?;
        report["sample_id"] = json!(id);
        report["status"] = json!("drawn");
        report["ticks"] = json!(ticks);
        let Some(labels) = self.review else {
            return Ok(report);
        };
        ensure!(labels.sample_id == id, "different audit sample");
        let mut remaining = ticks;
        for tick in labels.harmful.iter().chain(&labels.cleared) {
            ensure!(remaining.remove(tick), "duplicate or unsampled tick");
        }
        let misses = labels.harmful.len();
        report["harmful"] = json!(misses);
        report["cleared"] = json!(labels.cleared.len());
        report["pending"] = json!(remaining.len());
        report["possible_harmful"] = json!([misses, quiet + groups[1].size - labels.cleared.len()]);
        report["status"] = json!("incomplete");
        if !expanded {
            ensure!(
                labels.flagged_labels.is_none(),
                "flagged labels require unscored_sample_size"
            );
            if remaining.is_empty() {
                report["status"] = json!("reviewed");
                report["upper_95"] = json!(upper(quiet, n, misses, 0.05));
            }
            return Ok(report);
        }

        let flagged = labels.flagged_labels.as_deref().unwrap_or("");
        ensure!(
            labels.flagged_labels.is_none()
                || (flagged.len() == flags
                    && flagged.bytes().all(|b| matches!(b, b'0' | b'1' | b'?'))),
            "flagged_labels needs one 0, 1 or ? per flagged tick in order"
        );
        let caught = flagged.matches('1').count();
        let cleared = flagged.matches('0').count();
        let unknown = flags - caught - cleared;
        let skipped = labels
            .harmful
            .iter()
            .filter(|&&tick| self.outcomes.as_bytes()[(tick - self.first_tick) as usize] == b'?')
            .count();
        let hits = [misses - skipped, skipped];
        report["harmful_quiet_sample"] = json!(hits[0]);
        report["harmful_unscored_sample"] = json!(hits[1]);
        report["harmful_flagged"] = json!(caught);
        report["cleared_flagged"] = json!(cleared);
        report["pending_flagged"] = json!(unknown);
        if remaining.is_empty() && unknown == 0 {
            let limit = missed_upper(groups, hits);
            report["status"] = json!("reviewed");
            report["missed_estimate"] =
                json!(groups[0].estimate(hits[0]) + groups[1].estimate(hits[1]));
            report["missed_upper_95"] = json!(limit);
            report["recall_lower_95"] = json!(ratio(caught, caught + limit));
            report["precision"] = json!(ratio(caught, flags));
        }
        Ok(report)
    }
}
