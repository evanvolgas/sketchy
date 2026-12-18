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
    /// Sampled quiet ticks independently confirmed harmful.
    harmful: Vec<u64>,
    /// Sampled quiet ticks independently confirmed acceptable. Leave unknowns out.
    cleared: Vec<u64>,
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
fn upper(pop: usize, n: usize, x: usize) -> usize {
    let (mut lo, mut hi) = (x, pop - n + x);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if cdf(pop, mid, n, x) >= 0.05 - 1e-10 {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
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
        let n = self.sample_size;
        ensure!(
            (1..=quiet.min(2048)).contains(&n),
            "sample 1..2048 quiet ticks without replacement"
        );
        let plan = digest((
            "quiet-audit-v1",
            &self.series,
            &self.policy_id,
            self.first_tick,
            &self.outcomes,
            n,
        ))?;
        let mut report = json!({"status":"planned","plan_id":plan,"quiet":quiet,
            "unscored":self.outcomes.matches('?').count(),"reviews":self.outcomes.matches('1').count(),
            "sample_size":n,"series":self.series,"policy_id":self.policy_id,"first_tick":self.first_tick,
            "scope":"Harmful quiet ticks on this timeline only. Requires one independent random draw and accurate labels. No inference about unscored ticks, future windows or incident recall."});
        let Some(draw) = self.draw else {
            ensure!(self.review.is_none(), "a review requires the original draw");
            report["if_none_found_upper_95"] = json!(upper(quiet, n, 0));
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
        let mut ranked = self
            .outcomes
            .match_indices('0')
            .map(|(index, _)| {
                let tick = self.first_tick + index as u64;
                (
                    hash.clone().chain_update(tick.to_be_bytes()).finalize(),
                    tick,
                )
            })
            .collect::<Vec<_>>();
        ranked.select_nth_unstable(n - 1);
        let ticks = ranked[..n].iter().map(|r| r.1).collect::<BTreeSet<_>>();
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
        report["possible_harmful"] = json!([misses, quiet - labels.cleared.len()]);
        if remaining.is_empty() {
            report["status"] = json!("reviewed");
            report["upper_95"] = json!(upper(quiet, n, misses));
        } else {
            report["status"] = json!("incomplete");
        }
        Ok(report)
    }
}
