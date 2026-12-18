//! Directional, finite-memory CUSUM on seasonal residuals. See research/gradual.md.
use crate::{Monitor, Policy, Signal, Window};
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    Increase,
    Decrease,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Gradual {
    pub policy: Policy,
    /// Chronological profiles, including all reference training.
    pub windows: Vec<Window>,
    /// Configured nulls, invalid, tail or volume. Unsigned shape has no direction.
    pub signal: Signal,
    pub direction: Direction,
    /// Positive per-tick allowance. 0.005 means 0.5 percentage points for rates.
    pub allowance: f64,
    /// Positive cumulative threshold in fractional change times ticks.
    pub threshold: f64,
    /// Maximum consecutive eligible ticks a crossing can use, 2 through 256.
    pub lookback: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Observation {
    pub tick: u64,
    pub slot: u64,
    /// Number of valid records for tail, total rows otherwise.
    pub current_rows: u64,
    pub reference_rows: u64,
    /// Actual signed difference, even for a decrease chart.
    pub delta: f64,
    pub score: f64,
    /// Earliest tick in the winning suffix. None means the score is zero.
    pub since: Option<u64>,
    pub static_breach: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub review_only: bool,
    pub signal: Signal,
    pub direction: Direction,
    pub scored_ticks: usize,
    pub skipped_ticks: usize,
    pub training_ticks: usize,
    pub incomplete_ticks: usize,
    pub insufficient_ticks: usize,
    pub missing_ticks: u64,
    pub static_breach_ticks: usize,
    pub above_threshold_ticks: usize,
    pub crossings: Vec<Observation>,
    /// None when the most recent tick could not be assessed.
    pub latest: Option<Observation>,
    pub peak_score: Option<f64>,
}

impl Gradual {
    pub fn run(self) -> Result<Report> {
        let Self {
            policy,
            windows,
            signal,
            direction,
            allowance,
            threshold,
            lookback,
        } = self;
        ensure!(
            signal != Signal::Shape && policy.rules.iter().any(|r| r.signal == signal),
            "select a configured nulls, invalid, tail or volume signal"
        );
        ensure!(
            (2..=256).contains(&lookback),
            "lookback must be 2..256 ticks"
        );
        ensure!(
            allowance.is_finite() && allowance > 0. && threshold.is_finite() && threshold >= 1e-10,
            "expected a positive allowance and cumulative threshold of at least 1e-10"
        );
        if signal != Signal::Volume || matches!(direction, Direction::Decrease) {
            ensure!(
                allowance < 1. && threshold <= lookback as f64 * (1. - allowance),
                "threshold is unreachable even with the largest rate change"
            );
        }
        ensure!(
            !windows.is_empty()
                && windows.len() <= 2048
                && windows.len() * policy.layout.width() <= 100_000,
            "gradual replay size outside limits"
        );
        let mut monitor = Monitor::new(policy)?;
        let mut result = Report {
            review_only: true,
            signal,
            direction,
            scored_ticks: 0,
            skipped_ticks: 0,
            training_ticks: 0,
            incomplete_ticks: 0,
            insufficient_ticks: 0,
            missing_ticks: 0,
            static_breach_ticks: 0,
            above_threshold_ticks: 0,
            crossings: vec![],
            latest: None,
            peak_score: None,
        };
        let mut recent = VecDeque::with_capacity(lookback);
        let mut armed = true;
        let mut last = None;
        let sign = match direction {
            Direction::Increase => 1.,
            Direction::Decrease => -1.,
        };
        for w in windows {
            let d = monitor.observe(w)?;
            if let Some(t) = last
                && d.gap
            {
                result.missing_ticks += d.tick - t - 1;
                recent.clear();
                armed = true;
            }
            last = Some(d.tick);
            let reading = d
                .signals
                .iter()
                .find(|s| s.signal == signal && s.value.is_some());
            let (Some(e), Some(r)) = (d.evidence.as_ref(), reading) else {
                recent.clear();
                armed = true;
                result.skipped_ticks += 1;
                match d.status.as_str() {
                    "incomplete" => result.incomplete_ticks += 1,
                    "training" => result.training_ticks += 1,
                    _ if d.learning && signal == Signal::Tail => result.training_ticks += 1,
                    _ => result.insufficient_ticks += 1,
                }
                result.latest = None;
                continue;
            };
            // Volume readings use the absolute effect for the static rule.
            // Evidence preserves the signed change for both directions.
            let delta = if signal == Signal::Volume {
                e.volume
            } else {
                r.value
            }
            .expect("supported reading has a measured effect");
            if recent.len() == lookback {
                recent.pop_front();
            }
            // Limit positive influence so that a lone spike cannot cross
            // from rest. Keep opposing evidence in full.
            recent.push_back((d.tick, (sign * delta - allowance).min(threshold / 2.)));
            let (mut sum, mut score, mut since) = (0., 0., None);
            // Scan suffixes directly to bound memory and eliminate subtraction
            // of long-running prefix sums. A tie favors the shortest suffix.
            for &(tick, increment) in recent.iter().rev() {
                sum += increment;
                if sum > score {
                    score = sum;
                    since = Some(tick);
                }
            }
            let support = |counts: &crate::Counts| {
                if signal == Signal::Tail {
                    counts.valid()
                } else {
                    counts.rows()
                }
            };
            let reference = if signal == Signal::Tail {
                e.distribution_reference.as_ref().unwrap_or(&e.reference)
            } else {
                &e.reference
            };
            let point = Observation {
                tick: d.tick,
                slot: d.slot,
                current_rows: support(&e.current),
                reference_rows: support(reference),
                delta,
                score,
                since,
                static_breach: r.breached,
            };
            result.scored_ticks += 1;
            result.static_breach_ticks += usize::from(r.breached);
            result.peak_score = Some(score.max(result.peak_score.unwrap_or(0.)));
            let above = score >= threshold * (1. - 1e-12);
            if above {
                result.above_threshold_ticks += 1;
            } else if score < threshold / 2. {
                armed = true;
            }
            if above && armed {
                armed = false;
                result.crossings.push(point.clone());
            }
            result.latest = Some(point);
        }
        Ok(result)
    }
}
