//! One global review for a fixed family of larger-is-worse measurements.
//! Rank the current row *and* the calibration rows symmetrically. The clean
//! rows may have dependent columns, but must be exchangeable across time.
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
};

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Row {
    tick: u64,
    /// Assign before observing drift, e.g. a promotion or model revision.
    context: Option<String>,
    /// Predetermined, aligned measurements. Higher always means more unusual.
    scores: BTreeMap<String, Option<f64>>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DriftPanel {
    /// Clean history in increasing tick order, scored by the same frozen detectors.
    history: Vec<Row>,
    current: Row,
    /// Single-window review level. Default 0.05. Not a rolling alert budget.
    #[serde(default = "level")]
    alpha: f64,
}

fn level() -> f64 {
    0.05
}

// The largest observation has rank 1. Every tie gets the least surprising
// rank in its group. For example [4, 4, 1] gives [2, 2, 3].
fn ranks(n: usize, cmp: impl Fn(usize, usize) -> Ordering) -> Vec<usize> {
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_unstable_by(|&i, &j| cmp(i, j));
    let mut result = vec![0; n];
    let mut rank = n;
    for group in order.chunk_by(|&i, &j| cmp(i, j) == Ordering::Equal) {
        for &i in group {
            result[i] = rank;
        }
        rank -= group.len();
    }
    result
}

#[derive(Clone, Copy)]
struct Peak {
    rank: usize,
    gap: f64,
}
impl Peak {
    // With many columns several rows can be best on at least one.
    // Break those ties by relative magnitude without changing rank order.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| self.gap.total_cmp(&other.gap))
    }
}

fn gaps(values: &[f64]) -> (f64, f64) {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let last = sorted.len() - 1;
    let middle = sorted[last / 2];
    let width = sorted[last * 9 / 10] - middle;
    if width > 0. {
        return (middle, width);
    }
    // Discrete signals can have identical quantiles. Use the whole pooled
    // column, in sorted order, so permuting rows cannot affect the scale.
    let scale = sorted[0].abs().max(sorted[last].abs());
    if scale == 0. {
        return (middle, 1.);
    }
    let n = sorted.len() as f64;
    let mean = sorted.iter().map(|x| x / scale).sum::<f64>() / n;
    let sd = (sorted
        .iter()
        .map(|x| (x / scale - mean).powi(2))
        .sum::<f64>()
        / n)
        .sqrt();
    (middle, (sd * scale).max(f64::MIN_POSITIVE))
}

// Compare derived ranks on a fixed grid. Even sums of logs for equal
// products can otherwise differ in the last bit. Never round raw inputs.
fn stable(value: f64) -> f64 {
    (value.min(1e100) * 1e9).round() / 1e9
}

// A spike and a broad change can both rank first in their own test.
// Break such ties by how far each stands above typical pooled values.
fn relative(values: &[f64]) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let n = sorted.len();
    let mid = (sorted[(n - 1) / 2] + sorted[n / 2]) / 2.;
    let width = sorted[(n - 1) * 9 / 10] - mid;
    let scale = if width > 0. { width } else { 1. };
    values
        .iter()
        .map(|x| stable((x - mid).max(0.) / scale))
        .collect()
}

fn valid(s: &str) -> bool {
    (1..=256).contains(&s.len()) && s.trim() == s && !s.chars().any(char::is_control)
}

impl DriftPanel {
    pub fn run(self) -> Result<Value> {
        let current = &self.current;
        let d = current.scores.len();
        ensure!(
            (1..=128).contains(&d)
                && self.history.len() <= 4096
                && (self.history.len() + 1) * d <= 200_000,
            "expected 1..128 measurements, at most 4096 past windows and 200000 values"
        );
        ensure!(
            self.alpha > 0. && self.alpha <= 0.5,
            "expected 0 < alpha <= 0.5"
        );
        ensure!(
            current.scores.keys().all(|name| valid(name)),
            "invalid measurement name"
        );
        let mut previous = None;
        let mut pool = vec![];
        let mut missing = BTreeSet::new();
        for row in self.history.iter().chain([current]) {
            ensure!(
                previous.is_none_or(|tick| tick < row.tick),
                "expected strictly increasing ticks"
            );
            previous = Some(row.tick);
            ensure!(
                row.context.is_some() == current.context.is_some()
                    && row.context.as_deref().is_none_or(valid),
                "provide a valid context on every row or none"
            );
            ensure!(
                row.scores.keys().eq(current.scores.keys()),
                "measurement names changed"
            );
            ensure!(
                row.scores.values().flatten().all(|v| v.abs() <= 1e100),
                "measurement outside finite range"
            );
            if row.context == current.context {
                pool.push(row);
                missing.extend(
                    row.scores
                        .iter()
                        .filter(|(_, v)| v.is_none())
                        .map(|(k, _)| k),
                );
            }
        }
        let n = pool.len();
        let last = n - 1;
        let floor = 1. / n as f64;
        let mut result = json!({"advisory_only":true,"tick":current.tick,"context":current.context,
            "history_ticks":self.history.len(),"matched_ticks":last,"measurements":d,
            "alpha":self.alpha,"rank_resolution":floor,"min_p_value":null,
            "limitations":"One global test assuming exchangeable clean windows. Repeated looks, changing baselines and post-hoc selection can invalidate the level. Component ranks are descriptive only."});
        if !missing.is_empty() || last < 19 || floor > self.alpha {
            result["status"] = json!("abstain");
            result["p_value"] = Value::Null;
            result["reason"] = json!(if !missing.is_empty() {
                "unsupported_scores"
            } else {
                "insufficient_calibration"
            });
            result["unsupported"] = json!(missing);
            return Ok(result);
        }
        let mut peaks = vec![Peak { rank: n, gap: 0. }; n];
        let mut terms = vec![Vec::with_capacity(d); n];
        let mut drivers = vec![];
        let mut max_gap = vec![0.0_f64; n];
        for name in current.scores.keys() {
            // Normalize signed zero before comparing. No missing scores remain.
            let values = pool
                .iter()
                .map(|r| r.scores[name].unwrap() + 0.)
                .collect::<Vec<_>>();
            let (median, width) = gaps(&values);
            let tail = ranks(n, |i, j| values[i].total_cmp(&values[j]));
            for (i, &rank) in tail.iter().enumerate() {
                let gap = stable((values[i] - median).max(0.) / width);
                max_gap[i] = max_gap[i].max(gap);
                let point = Peak { rank, gap };
                if point.cmp(&peaks[i]).is_gt() {
                    peaks[i] = point;
                }
                terms[i].push(rank);
                if i == last {
                    drivers.push((name, point, values[i], median));
                }
            }
        }
        // Sort before summing so a feature rename or permutation is immaterial.
        let aggregate = terms
            .iter_mut()
            .map(|row| {
                row.sort_unstable();
                stable(row.iter().map(|&r| (n as f64 / r as f64).ln()).sum::<f64>())
            })
            .collect::<Vec<_>>();
        let peak = ranks(n, |i, j| peaks[i].cmp(&peaks[j]));
        let broad = ranks(n, |i, j| aggregate[i].total_cmp(&aggregate[j]));
        let strongest = |i: usize| peak[i].min(broad[i]);
        // Re-rank the choice between both tests. Reporting their minimum p
        // without this final step would give two chances to trigger review.
        let spike_size = relative(&max_gap);
        let broad_size = relative(&aggregate);
        let size = |i: usize| spike_size[i].max(broad_size[i]);
        let combined = ranks(n, |i, j| {
            strongest(j)
                .cmp(&strongest(i))
                .then_with(|| size(i).total_cmp(&size(j)))
        });
        let p_value = combined[last] as f64 / n as f64;
        let attainable = *combined.iter().min().unwrap() as f64 / n as f64;
        result["min_p_value"] = json!(attainable);
        result["limited_by_ties"] = json!(attainable > self.alpha);
        drivers.sort_by(|a, b| b.1.cmp(&a.1));
        result["status"] = json!(if p_value <= self.alpha {
            "review"
        } else {
            "quiet"
        });
        result["p_value"] = json!(p_value);
        result["peak_rank"] = json!(peak[last]);
        result["aggregate_rank"] = json!(broad[last]);
        result["drivers"]=Value::Array(drivers.iter().take(5).map(|(name,point,value,median)|
            json!({"name":name,"score":value,"pooled_median":median,"tail_rank":point.rank})).collect());
        Ok(result)
    }
}
