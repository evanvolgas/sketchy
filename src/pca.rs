//! Frozen PCA for named, aligned window summaries. The first half fits every
//! transformation. The next quarter calibrates one joint rank. The untouched
//! suffix describes subsequent behavior without changing the detector.
//! A context selects comparable windows before this split. The caller supplies
//! the labels and is responsible for choosing them independently of the scores.
//!
//! The automatic rule keeps a low-dimensional subspace when that explains
//! 90% of training variance. When more than half the directions are needed
//! it uses all numerically supported directions and adds the largest squared
//! standardized feature. This can dilute small changes in a quiet relationship.
//! For an expected equality check the constraint directly.
//!
//! Compare an unrounded score to each calibration score multiplied by
//! 1 + relative_tie_margin. Near ties count against opening a review.
mod eigen;

use crate::wap::digest;
use anyhow::{Result, ensure};
use eigen::{Axis, dot};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

const VERSION: u32 = 1;
const LIMITS: &str = "Experimental. The rank assumes exchangeable clean calibration and future windows. A frozen model can flag more often than its nominal rate. Dependence and drift can further change the rate. Pooling directions can hide small changes in quiet relationships. Contributions may spread across linked features and do not establish cause.";
const MAX_CELLS: usize = 100_000;
const RELATIVE_TIE_MARGIN: f64 = 1e-12;

// Equal theoretical distances can differ after floating-point projection.
// Keep unrounded measurements and widen only the comparison boundary.
fn upper(value: f64) -> f64 {
    (value * (1. + RELATIVE_TIE_MARGIN)).min(f64::MAX)
}

fn complete() -> bool {
    true
}
fn alpha() -> f64 {
    0.05
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Summary {
    pub tick: u64,
    /// Required when fitting or scoring a context, for example "n=256".
    pub context: Option<String>,
    /// Same 2–32 named numerical features, definitions and units every tick.
    pub values: BTreeMap<String, f64>,
    /// Only complete, finite summaries can be scored.
    #[serde(default = "complete")]
    pub complete: bool,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PcaFit {
    series: String,
    /// Choose a context before seeing scores. Label every row or omit both
    /// this selector and all labels. No automatic binning or rescaling.
    /// Use 1–128 bytes without surrounding whitespace or control characters.
    context: Option<String>,
    /// Consecutive trusted windows, 80–4096 ticks, at most 100000 values.
    /// Need at least 80 matching windows and four per feature after selection.
    history: Vec<Summary>,
    /// Nominal per-window tail level. The 0.05 default is experimental.
    /// Calibration needs at least 1/alpha - 1 windows.
    #[serde(default = "alpha")]
    alpha: f64,
    /// Explicitly retain this many directions. Otherwise start with 90% of
    /// training variance, keeping ties together. If that takes more than half
    /// the axes, retain all usable axes and include max squared z in calibration.
    components: Option<usize>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PcaScore {
    pub series: String,
    /// The exact model from pca_fit. Authenticate stored models separately.
    pub model: Model,
    /// 1–2048 increasing ticks after the fit. Gaps are allowed. No adaptation.
    /// Split long requests into batches using the same model for MCP and HTTP.
    pub windows: Vec<Summary>,
    /// Return recent consecutive review runs within this batch instead of per-tick contributions.
    #[serde(default)]
    pub compact: bool,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Model {
    state: State,
    digest: String,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct State {
    version: u32,
    series: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    context: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_ticks: Option<usize>,
    through_tick: u64,
    // Only the selected windows count toward training and calibration.
    history_ticks: usize,
    alpha: f64,
    features: Vec<String>,
    means: Vec<f64>,
    // Two-part centers preserve differences when features have large offsets.
    mean_corrections: Vec<f64>,
    scales: Vec<f64>,
    axes: Vec<Axis>,
    selection: Selection,
    components: usize,
    normalizers: Metrics,
    calibration_scores: Vec<f64>,
}

#[derive(Clone, Copy, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Metrics {
    t_squared: f64,
    spe: f64,
    minor_t_squared: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_z_squared: Option<f64>,
}

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Selection {
    Explicit,
    AutoVariance,
    AutoFullRank,
}

#[derive(Serialize)]
struct Contribution {
    standardized: f64,
    residual: f64,
    t_squared: f64,
    spe: f64,
    minor_t_squared: f64,
}

#[derive(Serialize)]
pub struct Decision {
    pub tick: u64,
    pub score: f64,
    pub dominant: &'static str,
    pub p_value: f64,
    pub flagged: bool,
    pub status: &'static str,
    #[serde(flatten)]
    metrics: Metrics,
    contributions: BTreeMap<String, Contribution>,
}

#[derive(Serialize)]
pub struct ScoreReport {
    shadow_only: bool,
    series: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    model_digest: String,
    pub alpha: f64,
    /// Largest attainable p-value that can trigger a review, ignoring ties.
    pub attainable_alpha: f64,
    /// Review only when score > threshold. The threshold includes the tie margin.
    pub threshold: f64,
    pub relative_tie_margin: f64,
    selection: Selection,
    normalizers: Metrics,
    pub calibration_ticks: usize,
    pub min_p_value: f64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub decisions: Vec<Decision>,
    #[serde(skip_serializing_if = "Option::is_none")]
    review: Option<Value>,
    limitations: &'static str,
}

fn valid_name(s: &str) -> bool {
    !s.trim().is_empty() && s.len() <= 128
}

fn valid_context(s: &str) -> bool {
    valid_name(s) && s.trim() == s && !s.chars().any(char::is_control)
}

fn valid_features(features: &[String]) -> bool {
    (2..=32).contains(&features.len())
        && features.iter().all(|s| valid_name(s))
        && features.windows(2).all(|p| p[0] < p[1])
}

fn validate_rows(rows: &[Summary], features: &[String]) -> Result<()> {
    ensure!(
        rows.len() * features.len() <= MAX_CELLS,
        "at most 100000 feature values"
    );
    for r in rows {
        ensure!(
            r.complete && r.values.keys().eq(features) && r.values.values().all(|v| v.is_finite()),
            "need complete, finite values for exactly the fitted features at tick {}",
            r.tick
        );
    }
    Ok(())
}

fn normalize(column: &mut [f64]) -> Result<(f64, f64, f64)> {
    let n = column.len() as f64;
    let anchor = column[0];
    let mean = anchor + column.iter().map(|x| (x - anchor) / n).sum::<f64>();
    let correction = column.iter().map(|x| (x - mean) / n).sum::<f64>();
    let mut peak: f64 = 0.;
    for x in column.iter_mut() {
        *x = (*x - mean) - correction;
        peak = peak.max(x.abs());
    }
    // Normalize before squaring to avoid overflow or underflow in the variance.
    let variance = column.iter().map(|x| (x / peak).powi(2)).sum::<f64>() / (n - 1.);
    let scale = peak * variance.sqrt();
    ensure!(
        scale.is_normal(),
        "rescale features outside the supported numeric range"
    );
    for x in column {
        *x /= scale;
    }
    Ok((mean, correction, scale))
}

fn variance_floor(axes: &[Axis]) -> f64 {
    axes[0].eigenvalue * 1e-8
}

fn rank(axes: &[Axis]) -> usize {
    axes.iter()
        .take_while(|a| a.eigenvalue > variance_floor(axes))
        .count()
}

fn splits_tie(axes: &[Axis], k: usize) -> bool {
    k < axes.len() && axes[k - 1].eigenvalue - axes[k].eigenvalue <= 1e-10 * axes[0].eigenvalue
}

fn coverage_90(axes: &[Axis]) -> usize {
    let mut total = 0.;
    for (i, a) in axes.iter().enumerate() {
        total += a.eigenvalue;
        if upper(total) >= 0.9 * axes.len() as f64 && !splits_tie(axes, i + 1) {
            return i + 1;
        }
    }
    axes.len()
}

// A broad spectrum gives little reason to split off a noisy residual subspace.
// Keep the full usable basis and add the most extreme marginal to catch sparse changes.
fn automatic(axes: &[Axis]) -> (Selection, usize) {
    let k = coverage_90(axes);
    if 2 * k > axes.len() {
        (Selection::AutoFullRank, rank(axes))
    } else {
        (Selection::AutoVariance, k)
    }
}

fn q95(mut v: Vec<f64>) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    v[(95 * v.len()).div_ceil(100) - 1]
}

// Count attainable ranks directly. floor(alpha * (n+1)) can lose a rank
// at exact decimal boundaries such as 0.29 with 99 calibration windows.
fn allowed_ranks(n: usize, alpha: f64) -> usize {
    (1..=n)
        .take_while(|&i| i as f64 / (n + 1) as f64 <= alpha)
        .count()
}

impl State {
    fn validate(&self) -> Result<()> {
        let d = self.features.len();
        let n = self.history_ticks;
        let total = self.total_ticks.unwrap_or(n);
        let m = self.calibration_scores.len();
        ensure!(
            self.version == VERSION
                && valid_name(&self.series)
                && self.context.is_some() == self.total_ticks.is_some()
                && self.context.as_deref().is_none_or(valid_context)
                && valid_features(&self.features)
                && (80..=4096).contains(&total)
                && total * d <= MAX_CELLS
                && n <= total
                && n >= 4 * d
                && self.through_tick >= total as u64 - 1
                && self.through_tick < u64::MAX
                && m == 3 * n / 4 - n / 2
                && self.alpha < 1.
                && allowed_ranks(m, self.alpha) > 0,
            "invalid PCA version, dimensions or calibration support"
        );
        let a = &self.axes;
        ensure!(
            eigen::valid(a, d)
                && (1..=rank(a)).contains(&self.components)
                && !splits_tie(a, self.components)
                && (self.selection == Selection::Explicit
                    || (self.selection, self.components) == automatic(a)),
            "invalid PCA directions"
        );
        let s = self.normalizers;
        ensure!(
            [&self.means, &self.mean_corrections, &self.scales]
                .iter()
                .all(|v| v.len() == d && v.iter().all(|x| x.is_finite()))
                && self.scales.iter().all(|x| *x > 0. && x.is_normal())
                && [s.t_squared, s.spe, s.minor_t_squared]
                    .iter()
                    .all(|x| x.is_finite())
                && s.t_squared >= 1.
                && s.minor_t_squared >= 1.
                && s.spe >= variance_floor(a)
                && s.max_z_squared.is_some() == (self.selection == Selection::AutoFullRank)
                && s.max_z_squared.is_none_or(|x| x.is_finite() && x >= 1.)
                && self
                    .calibration_scores
                    .iter()
                    .all(|x| x.is_finite() && *x >= 0.)
                && self.calibration_scores.windows(2).all(|w| w[0] <= w[1]),
            "invalid PCA scaling or calibration scores"
        );
        Ok(())
    }

    fn attainable_alpha(&self) -> f64 {
        let n = self.calibration_scores.len();
        allowed_ranks(n, self.alpha) as f64 / (n + 1) as f64
    }

    fn threshold(&self) -> f64 {
        let n = self.calibration_scores.len();
        upper(self.calibration_scores[n - allowed_ranks(n, self.alpha)])
    }

    fn p_value(&self, score: f64) -> f64 {
        let cal = &self.calibration_scores;
        let smaller = cal.partition_point(|&x| upper(x) < score);
        (cal.len() + 1 - smaller) as f64 / (cal.len() + 1) as f64
    }

    fn standardize(&self, r: &Summary) -> Vec<f64> {
        r.values
            .values()
            .enumerate()
            .map(|(j, x)| ((x - self.means[j]) - self.mean_corrections[j]) / self.scales[j])
            .collect()
    }

    fn project(&self, z: &[f64]) -> Result<(Metrics, Vec<f64>)> {
        let mut m = Metrics::default();
        if self.selection == Selection::AutoFullRank {
            m.max_z_squared = Some(z.iter().map(|x| x * x).fold(0., f64::max));
        }
        let mut coords = Vec::with_capacity(z.len());
        for (j, a) in self.axes.iter().enumerate() {
            let y = dot(&a.loadings, z);
            coords.push(y);
            if j < self.components {
                m.t_squared += y * y / a.eigenvalue;
            } else {
                // The unweighted residual tracks total reconstruction error.
                // Separately protect quiet directions hidden by noisier residuals.
                m.spe += y * y;
                m.minor_t_squared += y * y / a.eigenvalue.max(variance_floor(&self.axes));
            }
        }
        ensure!(
            m.t_squared.is_finite()
                && m.spe.is_finite()
                && m.minor_t_squared.is_finite()
                && m.max_z_squared.is_none_or(f64::is_finite),
            "rescale features to keep PCA distances finite"
        );
        Ok((m, coords))
    }

    fn joint(&self, m: Metrics) -> Result<(f64, &'static str)> {
        let s = self.normalizers;
        let mut score = m.t_squared / s.t_squared;
        let mut dominant = "t_squared";
        for (value, label) in [
            (m.spe / s.spe, "spe"),
            (m.minor_t_squared / s.minor_t_squared, "minor_t_squared"),
            (
                m.max_z_squared.unwrap_or(0.) / s.max_z_squared.unwrap_or(1.),
                "max_z_squared",
            ),
        ] {
            if value > score {
                (score, dominant) = (value, label);
            }
        }
        ensure!(
            score.is_finite(),
            "rescale features to keep the joint score finite"
        );
        Ok((score, dominant))
    }

    fn measure(&self, r: &Summary) -> Result<f64> {
        Ok(self.joint(self.project(&self.standardize(r))?.0)?.0)
    }

    fn decision(&self, r: &Summary) -> Result<Decision> {
        let z = self.standardize(r);
        let (metrics, coords) = self.project(&z)?;
        let (score, dominant) = self.joint(metrics)?;
        let p_value = self.p_value(score);
        let flagged = p_value <= self.alpha;
        // Project the whitened coordinates back to the named feature basis.
        // Squared components are nonnegative and sum to each reported distance.
        let mut contributions = BTreeMap::new();
        for (i, name) in self.features.iter().enumerate() {
            let (mut retained, mut residual, mut minor) = (0., 0., 0.);
            for (j, (a, y)) in self.axes.iter().zip(&coords).enumerate() {
                let x = y * a.loadings[i];
                if j < self.components {
                    retained += x / a.eigenvalue.sqrt();
                } else {
                    residual += x;
                    minor += x / a.eigenvalue.max(variance_floor(&self.axes)).sqrt();
                }
            }
            contributions.insert(
                name.clone(),
                Contribution {
                    standardized: z[i],
                    residual,
                    t_squared: retained * retained,
                    spe: residual * residual,
                    minor_t_squared: minor * minor,
                },
            );
        }
        Ok(Decision {
            tick: r.tick,
            score,
            dominant,
            p_value,
            flagged,
            status: if flagged { "review" } else { "within_limits" },
            metrics,
            contributions,
        })
    }
}

impl PcaFit {
    // Validate the original schedule and schema, including excluded windows.
    fn validate_history(&self) -> Result<Vec<String>> {
        ensure!(
            valid_name(&self.series)
                && self.alpha > 0.
                && self.alpha < 1.
                && self.history.len() <= 4096,
            "need a named series, alpha between zero and one, and at most 4096 ticks"
        );
        ensure!(
            self.context.as_deref().is_none_or(valid_context),
            "invalid PCA context"
        );
        let Some(first) = self.history.first() else {
            return Ok(Vec::new());
        };
        let features: Vec<_> = first.values.keys().cloned().collect();
        ensure!(
            valid_features(&features)
                && self
                    .components
                    .is_none_or(|k| (1..=features.len()).contains(&k)),
            "need 2..32 named features and a valid component count"
        );
        validate_rows(&self.history, &features)?;
        for row in &self.history {
            ensure!(
                row.context.is_some() == self.context.is_some()
                    && row.context.as_deref().is_none_or(valid_context),
                "set pca_fit.context and a valid context on every row, or omit all labels (tick {})",
                row.tick
            );
        }
        ensure!(
            self.history
                .windows(2)
                .all(|w| w[0].tick.checked_add(1) == Some(w[1].tick)),
            "need consecutive historical ticks"
        );
        Ok(features)
    }

    pub fn run(self) -> Result<Value> {
        let features = self.validate_history()?;
        let d = features.len();
        let Self {
            series,
            context,
            mut history,
            alpha,
            components,
        } = self;
        let total = history.len();
        let through_tick = history.last().map_or(0, |r| r.tick);
        ensure!(through_tick < u64::MAX, "need space for a future tick");
        if context.is_some() {
            history.retain(|r| r.context == context);
        }
        let n = history.len();
        let train = n / 2;
        let split = 3 * n / 4;
        let m = split - train;
        let mut report = json!({
            "shadow_only":true,"status":"insufficient","series":series,"model":null,
            "alpha":alpha,"training_ticks":train,"calibration_ticks":m,"holdout_ticks":n-split,
            "min_p_value": (m>0).then(||1./(m+1) as f64),"limitations":LIMITS,
        });
        if total > 0 {
            report["through_tick"] = json!(through_tick);
        }
        if context.is_some() {
            report["context"] = json!(context);
            report["selected_ticks"] = json!(n);
            report["total_ticks"] = json!(total);
        }
        let Some(first) = history.first() else {
            report["blockers"] = json!(["insufficient_history"]);
            return Ok(report);
        };
        let mut blockers = Vec::new();
        if n < 80 || train < 2 * d {
            blockers.push("insufficient_history");
        }
        if allowed_ranks(m, alpha) == 0 {
            blockers.push("insufficient_calibration_resolution");
        }
        let constants: Vec<_> = features
            .iter()
            .filter(|s| {
                train > 0
                    && history[..train]
                        .iter()
                        .all(|r| r.values[*s] == first.values[*s])
            })
            .collect();
        if !constants.is_empty() {
            blockers.push("constant_features");
            report["constant_features"] = json!(constants);
        }
        if !blockers.is_empty() {
            report["blockers"] = json!(blockers);
            return Ok(report);
        }
        let mut columns = Vec::with_capacity(d);
        let (mut means, mut mean_corrections, mut scales) = (Vec::new(), Vec::new(), Vec::new());
        for s in &features {
            let mut col: Vec<_> = history[..train].iter().map(|r| r.values[s]).collect();
            let (mean, correction, scale) = normalize(&mut col)?;
            means.push(mean);
            mean_corrections.push(correction);
            scales.push(scale);
            columns.push(col);
        }
        let axes = eigen::decompose(columns)?;
        let (selection, k) =
            components.map_or_else(|| automatic(&axes), |k| (Selection::Explicit, k));
        report["selection"] = json!(selection);
        report["components_for_90_percent"] = json!(coverage_90(&axes));
        report["variance_floor"] = json!(variance_floor(&axes));
        report["rank"] = json!(rank(&axes));
        if k > rank(&axes) || splits_tie(&axes, k) {
            report["blockers"] = json!([if k > rank(&axes) {
                "components_exceed_rank"
            } else {
                "components_split_tie"
            }]);
            return Ok(report);
        }
        let mut state = State {
            version: VERSION,
            series,
            total_ticks: context.as_ref().map(|_| total),
            context,
            through_tick,
            history_ticks: n,
            alpha,
            features,
            means,
            mean_corrections,
            scales,
            axes,
            selection,
            components: k,
            normalizers: Metrics::default(),
            calibration_scores: Vec::new(),
        };
        let train_scores = history[..train]
            .iter()
            .map(|r| Ok(state.project(&state.standardize(r))?.0))
            .collect::<Result<Vec<_>>>()?;
        state.normalizers = Metrics {
            t_squared: q95(train_scores.iter().map(|m| m.t_squared).collect()).max(1.),
            spe: q95(train_scores.iter().map(|m| m.spe).collect()).max(variance_floor(&state.axes)),
            minor_t_squared: q95(train_scores.iter().map(|m| m.minor_t_squared).collect()).max(1.),
            max_z_squared: (selection == Selection::AutoFullRank).then(|| {
                q95(train_scores
                    .iter()
                    .filter_map(|m| m.max_z_squared)
                    .collect())
                .max(1.)
            }),
        };
        state.calibration_scores = history[train..split]
            .iter()
            .map(|r| state.measure(r))
            .collect::<Result<_>>()?;
        state.calibration_scores.sort_unstable_by(f64::total_cmp);
        state.validate()?;
        let threshold = state.threshold();
        let held = history[split..]
            .iter()
            .map(|r| state.measure(r))
            .collect::<Result<Vec<_>>>()?;
        let flags = held.iter().filter(|&&x| x > threshold).count();
        let explained = state.axes[..k].iter().map(|a| a.eigenvalue).sum::<f64>() / d as f64;
        report["status"] = json!("shadow");
        report["blockers"] = json!([]);
        report["components"] = json!(k);
        report["explained_variance_ratio"] = json!(explained.min(1.));
        report["attainable_alpha"] = json!(state.attainable_alpha());
        report["threshold"] = json!(threshold);
        report["relative_tie_margin"] = json!(RELATIVE_TIE_MARGIN);
        report["holdout"] = json!({"ticks":held.len(),"flagged":flags,
            "flag_rate":flags as f64/held.len() as f64,"score_q95":q95(held)});
        report["model"] = json!(Model {
            digest: digest(("pca-v1", &state))?,
            state
        });
        Ok(report)
    }
}

// Count every flag, including isolated changes. A gap is not evidence of
// recovery, and two changes in the same run may have different causes.
fn review(decisions: &[Decision]) -> Value {
    fn peak(rows: &[Decision]) -> Value {
        let mut top = &rows[0];
        for d in rows {
            if d.score > top.score {
                top = d;
            }
        }
        json!({"tick":top.tick,"score":top.score,"p_value":top.p_value,"dominant":top.dominant})
    }
    let mut recent = Vec::new();
    let mut flagged = 0;
    let mut runs = 0;
    for group in decisions
        .chunk_by(|a, b| a.flagged == b.flagged && b.tick - a.tick == 1)
        .rev()
    {
        if !group[0].flagged {
            continue;
        }
        runs += 1;
        flagged += group.len();
        if recent.len() < 5 {
            recent.push(
                json!({"first":group[0].tick,"last":group.last().unwrap().tick,
                "windows":group.len(),"peak":peak(group)}),
            );
        }
    }
    recent.reverse();
    let first = decisions[0].tick;
    let last = decisions.last().unwrap().tick;
    let mut summary = json!({"batch_only":true,"first":first,"last":last,"windows":decisions.len(),
        "unscored_between":last-first-(decisions.len()-1) as u64,
        "flagged":flagged,"runs":runs,"omitted_runs":runs-recent.len(),
        "peak":(flagged>0).then(||peak(decisions)), "recent":recent});
    if runs > recent.len() {
        // Retain the exact position of older isolated changes without sending
        // thousands of per-feature contribution maps.
        let flags: String = decisions
            .iter()
            .map(|d| if d.flagged { '1' } else { '0' })
            .collect();
        summary["flags_in_input_order"] = json!(flags);
    }
    summary
}

impl PcaScore {
    pub fn run(self) -> Result<ScoreReport> {
        let state = &self.model.state;
        state.validate()?;
        ensure!(
            self.model.digest == digest(("pca-v1", state))?,
            "PCA model changed"
        );
        ensure!(
            self.series == state.series
                && (1..=2048).contains(&self.windows.len())
                && self.windows[0].tick > state.through_tick
                && self.windows.windows(2).all(|w| w[0].tick < w[1].tick),
            "expected same series and 1..2048 increasing ticks after the frozen PCA history"
        );
        validate_rows(&self.windows, &state.features)?;
        let decisions: Vec<Decision> = self
            .windows
            .iter()
            .map(|r| {
                ensure!(
                    r.context == state.context,
                    "PCA context mismatch at tick {}. This model expects {}",
                    r.tick,
                    state.context.as_deref().unwrap_or("an unlabeled window")
                );
                state.decision(r)
            })
            .collect::<Result<_>>()?;
        let n = state.calibration_scores.len();
        Ok(ScoreReport {
            shadow_only: true,
            series: self.series,
            context: state.context.clone(),
            model_digest: self.model.digest,
            alpha: state.alpha,
            threshold: state.threshold(),
            relative_tie_margin: RELATIVE_TIE_MARGIN,
            attainable_alpha: state.attainable_alpha(),
            selection: state.selection,
            normalizers: state.normalizers,
            calibration_ticks: n,
            min_p_value: 1. / (n + 1) as f64,
            review: self.compact.then(|| review(&decisions)),
            decisions: if self.compact { Vec::new() } else { decisions },
            limitations: LIMITS,
        })
    }
}
