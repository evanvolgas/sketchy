//! Exact, bounded histograms and a deterministic single-series replay engine.
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io::Read;

pub mod alerts;
pub mod arguments;
pub mod attention;
pub mod brief;
pub mod calibration;
mod csv_input;
pub mod dbt;
pub mod demo;
pub mod embedding;
pub mod gradual;
mod investigation;
pub mod joint;
#[cfg(feature = "history")]
pub mod journal;
pub mod learn;
pub mod mix;
mod monitor;
mod observation;
pub mod operations;
pub mod panel;
pub mod pca;
#[cfg(feature = "postgres")]
pub mod pg;
pub mod quiet;
pub mod relationships;
pub mod server;
pub mod shape;
pub mod snapshots;
pub mod sql;
pub mod stream;
pub mod wap;

pub use monitor::*;

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Layout {
    pub column: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cuts: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub levels: Vec<String>,
}

impl Layout {
    // JSON intermediaries may drop a negative sign on zero. Give newly
    // learned policies and SQL history plans one stable representation.
    pub(crate) fn normalize_zeros(&mut self) {
        for x in &mut self.cuts {
            if *x == 0. {
                *x = 0.;
            }
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(!self.column.is_empty(), "empty column name");
        ensure!(
            self.cuts.is_empty() != self.levels.is_empty(),
            "specify either cuts or levels"
        );
        ensure!(self.width() <= 1025, "too many bins");
        ensure!(
            self.cuts.iter().all(|x| x.is_finite()) && self.cuts.windows(2).all(|w| w[0] < w[1]),
            "cuts must be finite and increasing"
        );
        ensure!(
            self.levels.iter().all(|x| !x.is_empty())
                && self.levels.iter().collect::<HashSet<_>>().len() == self.levels.len(),
            "levels must be nonempty and unique"
        );
        Ok(())
    }

    fn width(&self) -> usize {
        self.cuts.len() + self.levels.len() + 1
    }

    pub fn profile(&self, input: impl Read) -> Result<Counts> {
        self.validate()?;
        let mut counts = Counts::empty(self);
        visit_field(input, &self.column, |value| {
            if value.is_empty() {
                counts.nulls += 1;
            } else if !self.levels.is_empty() {
                let i = self
                    .levels
                    .iter()
                    .position(|s| s == value)
                    .unwrap_or(self.levels.len());
                counts.bins[i] += 1;
            } else if let Ok(x) = value.parse::<f64>()
                && x.is_finite()
            {
                counts.bins[self.cuts.partition_point(|cut| *cut <= x)] += 1;
            } else {
                counts.invalid += 1;
            }
        })?;
        counts.validate(self)?;
        Ok(counts)
    }
}

fn visit_field(input: impl Read, column: &str, mut f: impl FnMut(&str)) -> Result<()> {
    let mut reader = csv_input::reader(input);
    let mut indices = reader
        .headers()?
        .iter()
        .enumerate()
        .filter(|(_, name)| *name == column)
        .map(|(i, _)| i);
    let (Some(i), None) = (indices.next(), indices.next()) else {
        bail!("expected exactly one column named {column:?}")
    };
    for record in reader.records() {
        f(&record?[i]);
    }
    Ok(())
}

/// Exact nearest-rank estimates for reference exploration only. Production
/// profiles keep fixed bins, never re-fitting them to the comparison window.
pub fn describe(input: impl Read, column: &str) -> Result<serde_json::Value> {
    ensure!(!column.is_empty(), "empty column name");
    let (mut values, mut nulls, mut invalid) = (Vec::new(), 0_u64, 0_u64);
    visit_field(input, column, |s| {
        if s.is_empty() {
            nulls += 1;
        } else if let Ok(x) = s.parse::<f64>()
            && x.is_finite()
        {
            values.push(x);
        } else {
            invalid += 1;
        }
    })?;
    let n = values.len();
    if n == 0 {
        return Ok(
            serde_json::json!({"valid":0,"nulls":nulls,"invalid":invalid,"layout":null,
            "reason":"No finite numeric values"}),
        );
    }
    values.sort_unstable_by(f64::total_cmp);
    let mut cuts = Vec::new();
    let mut quantiles = std::collections::BTreeMap::new();
    for pct in [1usize, 5, 10, 25, 50, 75, 90, 95, 99] {
        let v = values[(pct * n).div_ceil(100) - 1];
        quantiles.insert(format!("p{pct:02}"), v);
        cuts.push(v);
    }
    cuts.dedup();
    let layout = Layout {
        column: column.into(),
        cuts,
        levels: Vec::new(),
    };
    let mut counts = Counts {
        nulls,
        invalid,
        ..Counts::empty(&layout)
    };
    for &x in &values {
        counts.bins[layout.cuts.partition_point(|cut| *cut <= x)] += 1;
    }
    Ok(
        serde_json::json!({"valid":n,"nulls":nulls,"invalid":invalid,"min":values[0],"max":values[n-1],
        "quantiles":quantiles,"bins":counts.bins,"layout":layout,
        "guidance":if layout.cuts.len()==1 {"Quantiles coincide. Add domain boundaries on both sides before monitoring."}
                    else {"Review cut ties and add decision boundaries. Freeze this layout across windows."}}),
    )
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    pub bins: Vec<u64>,
    pub nulls: u64,
    pub invalid: u64,
}

impl Counts {
    pub fn empty(layout: &Layout) -> Self {
        Self {
            bins: vec![0; layout.width()],
            nulls: 0,
            invalid: 0,
        }
    }
    fn validate(&self, layout: &Layout) -> Result<()> {
        ensure!(self.bins.len() == layout.width(), "wrong bin count");
        let total = self.bins.iter().map(|&x| x as u128).sum::<u128>()
            + self.nulls as u128
            + self.invalid as u128;
        ensure!(
            total <= 1 << 53,
            "total exceeds exact binary64 integer range"
        );
        Ok(())
    }

    /// Sum disjoint shards. The caller must verify their identity and coverage.
    pub fn merge(&self, other: &Self, layout: &Layout) -> Result<Self> {
        layout.validate()?;
        self.merge_validated_layout(other, layout)
    }

    // Reuse the learner's fixed, already validated dictionary. Counts
    // still need validation on every merge, including the result.
    fn merge_validated_layout(&self, other: &Self, layout: &Layout) -> Result<Self> {
        self.validate(layout)?;
        other.validate(layout)?;
        let merged = Self {
            bins: self
                .bins
                .iter()
                .zip(&other.bins)
                .map(|(a, b)| a + b)
                .collect(),
            nulls: self.nulls + other.nulls,
            invalid: self.invalid + other.invalid,
        };
        merged.validate(layout)?;
        Ok(merged)
    }
    fn valid(&self) -> u64 {
        self.bins.iter().sum()
    }
    fn rows(&self) -> u64 {
        self.valid() + self.nulls + self.invalid
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Window {
    pub series: String,
    pub layout: Layout,
    pub tick: u64,
    pub complete: bool,
    #[serde(flatten)]
    pub counts: Counts,
}

#[derive(Debug, Serialize)]
pub struct Contrast {
    /// For numeric data, cumulative share strictly below cuts[bin].
    /// For categorical data, share in levels[bin] or the final OTHER bin.
    pub scope: &'static str,
    pub bin: usize,
    pub below: Option<f64>,
    pub reference_share: f64,
    pub current_share: f64,
    pub delta_pp: f64,
}

#[derive(Debug, Serialize)]
pub struct Evidence {
    pub reference: Counts,
    /// Present only when shape and tail were fitted to different supported windows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distribution_reference: Option<Counts>,
    pub current: Counts,
    pub reference_windows: u64,
    pub shape: Option<f64>,
    /// Numeric only. Upper bound on the empirical CDF gap within any bin.
    /// This is a resolution diagnostic, never an alarm or a confidence level.
    pub shape_upper_bound: Option<f64>,
    /// First bin attaining that bound. Consider adding a cut here on both sides.
    pub refine_bin: Option<usize>,
    pub peak_bin: Option<usize>,
    pub largest_change: Option<Contrast>,
    pub tail: Option<f64>,
    pub nulls: Option<f64>,
    pub invalid: Option<f64>,
    pub volume: Option<f64>,
}

// Each profile is bounded to 2^53 rows. Subtract cross-products before
// rounding so a one-row shift near a large baseline remains measurable.
fn share_delta(old: u64, old_total: u64, new: u64, new_total: u64) -> i128 {
    i128::from(new) * i128::from(old_total) - i128::from(old) * i128::from(new_total)
}

fn share_change(old: u64, old_total: u64, new: u64, new_total: u64) -> f64 {
    share_delta(old, old_total, new, new_total) as f64
        / (u128::from(old_total) * u128::from(new_total)) as f64
}

/// Compare conditional distributions of valid rows separately from data quality.
pub fn compare(layout: &Layout, base: &Counts, windows: u64, now: &Counts) -> Result<Evidence> {
    layout.validate()?;
    compare_validated_layout(layout, base, windows, now)
}

// During learning the same dictionary is used for every comparison.
fn compare_validated_layout(
    layout: &Layout,
    base: &Counts,
    windows: u64,
    now: &Counts,
) -> Result<Evidence> {
    base.validate(layout)?;
    now.validate(layout)?;
    ensure!(windows > 0, "empty reference");
    let (nv, mv) = (base.valid(), now.valid());
    let (n, m) = (nv as f64, mv as f64);
    let (a, b) = (base.rows(), now.rows());
    let mut out = Evidence {
        reference: base.clone(),
        distribution_reference: None,
        current: now.clone(),
        reference_windows: windows,
        shape: None,
        shape_upper_bound: None,
        refine_bin: None,
        peak_bin: None,
        largest_change: None,
        tail: None,
        nulls: (a > 0 && b > 0).then(|| share_change(base.nulls, a, now.nulls, b)),
        invalid: (a > 0 && b > 0).then(|| share_change(base.invalid, a, now.invalid, b)),
        volume: (a > 0)
            .then(|| (i128::from(b) * i128::from(windows) - i128::from(a)) as f64 / a as f64),
    };
    if n > 0. && m > 0. {
        let mut peak = 0.;
        let mut distance = 0.;
        let mut moved = 0_i128;
        let (mut left, mut right) = (0, 0);
        for (i, (&x, &y)) in base.bins.iter().zip(&now.bins).enumerate() {
            let change = if layout.cuts.is_empty() {
                // Total variation equals the sum of positive changes.
                // Round once so reordering levels cannot change the score.
                let delta = share_delta(x, nv, y, mv);
                moved += delta.max(0);
                delta as f64 / (n * m)
            } else {
                // At an unknown cut inside this bin each CDF is between its
                // start and its end. Bound both directions, rounding outward.
                let a0 = (left as f64 / n).next_down();
                let b0 = (right as f64 / m).next_down();
                left += x;
                right += y;
                let a1 = (left as f64 / n).next_up();
                let b1 = (right as f64 / m).next_up();
                let upper = (a1 - b0).max(b1 - a0).next_up().min(1.);
                if out.shape_upper_bound.is_none_or(|old| upper > old) {
                    out.shape_upper_bound = Some(upper);
                    out.refine_bin = Some(i);
                }
                if i == layout.cuts.len() {
                    out.tail = Some(share_change(x, nv, y, mv));
                    break;
                }
                let change = share_change(left, nv, right, mv);
                distance = f64::max(distance, change.abs());
                change
            };
            let gap = change.abs();
            if gap > peak {
                peak = gap;
                out.peak_bin = Some(i);
                let (scope, reference_share, current_share) = if layout.cuts.is_empty() {
                    (
                        if i == layout.levels.len() {
                            "other"
                        } else {
                            "level"
                        },
                        x as f64 / n,
                        y as f64 / m,
                    )
                } else {
                    ("below", left as f64 / n, right as f64 / m)
                };
                out.largest_change = Some(Contrast {
                    scope,
                    bin: i,
                    below: layout.cuts.get(i).copied(),
                    reference_share,
                    current_share,
                    delta_pp: 100. * change,
                });
            }
        }
        if layout.cuts.is_empty() {
            distance = moved as f64 / (n * m);
        }
        out.shape = Some(distance.min(1.));
    }
    Ok(out)
}
