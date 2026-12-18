//! Bounded summaries of embedding length and direction. Keep these aggregates
//! private too. A small cohort's directional sum can reveal individual data.
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

mod fit;
pub use fit::{EmbeddingFit, fit_jsonl, profile_jsonl};

const MAX_ROWS: u64 = 1 << 53;
const Q: i128 = 1 << 30;
const MAX_SHARDS: usize = 1024;

// Serde's default wrong-type error may include the rejected value.
fn vectors<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(input: D) -> Result<T, D::Error> {
    T::deserialize(input).map_err(|_| serde::de::Error::custom("expected numeric embedding arrays"))
}

#[derive(Deserialize, Serialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
struct Space {
    /// Immutable encoder name and revision.
    model: String,
    /// Revision of tokenization, pooling, normalization and any transforms.
    preprocessing: String,
    dimensions: usize,
}

fn label(s: &str) -> bool {
    (1..=256).contains(&s.len()) && s.trim() == s && !s.chars().any(char::is_control)
}

impl Space {
    fn validate(&self) -> Result<()> {
        ensure!(
            label(&self.model)
                && label(&self.preprocessing)
                && (1..=8192).contains(&self.dimensions),
            "provide model and preprocessing identifiers (1..256 bytes) and 1..8192 dimensions"
        );
        Ok(())
    }

    fn validate_inline(&self, vectors: &[Vec<f64>]) -> Result<()> {
        ensure!(
            (1..=32768).contains(&vectors.len())
                && vectors.len() * self.dimensions <= 1 << 20
                && vectors.iter().all(|v| v.len() == self.dimensions),
            "expected 1..32768 vectors of the declared dimension, at most 1048576 components"
        );
        Ok(())
    }
}

/// Treat the fitted layout as opaque. Both cut arrays use integer codes.
#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Layout {
    version: u8,
    space: Space,
    seed: u32,
    norm_cuts: Vec<i64>,
    projection_cuts: Vec<Vec<i64>>,
    /// Inclusive nonzero sample extrema. Norm first, then each projection.
    sample_bounds: Vec<[i64; 2]>,
    id: String,
}

impl Layout {
    fn digest(&self) -> Result<String> {
        crate::wap::digest((
            "embedding",
            self.version,
            &self.space,
            self.seed,
            &self.norm_cuts,
            &self.projection_cuts,
            &self.sample_bounds,
        ))
    }

    fn validate(&self) -> Result<()> {
        self.space.validate()?;
        let sorted =
            |cuts: &[i64]| (1..64).contains(&cuts.len()) && cuts.windows(2).all(|p| p[0] < p[1]);
        ensure!(
            self.version == 1
                && sorted(&self.norm_cuts)
                && self.norm_cuts.len() > 1
                && self.norm_cuts[0] == 1
                && (1..=128).contains(&self.projection_cuts.len())
                && self.projection_cuts.iter().all(|v| sorted(v))
                && self.sample_bounds.len() == self.projection_cuts.len() + 1
                && self.sample_bounds[0][0] > 0
                && std::iter::once(&self.norm_cuts[1..])
                    .chain(self.projection_cuts.iter().map(Vec::as_slice))
                    .zip(&self.sample_bounds)
                    .all(|(cuts, &[lo, hi])| lo <= hi
                        && lo <= cuts[0]
                        && hi.saturating_add(1) >= cuts[cuts.len() - 1])
                && self.digest()? == self.id,
            "invalid or changed embedding layout"
        );
        Ok(())
    }
}

// SplitMix64 with a specified byte order. Each coefficient is a centered
// sum of eight uniform bytes. Varying magnitudes help distinguish sparse
// directions that are indistinguishable with sign-only coefficients.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

fn directions(seed: u32, count: usize, dimensions: usize) -> Vec<Vec<i32>> {
    let mut rng = Rng(seed.into());
    (0..count)
        .map(|_| {
            let mut w: Vec<_> = (0..dimensions)
                .map(|_| {
                    rng.next()
                        .to_le_bytes()
                        .into_iter()
                        .map(i32::from)
                        .sum::<i32>()
                        - 1020
                })
                .collect();
            if w.iter().all(|x| *x == 0) {
                w[0] = 1;
            }
            w
        })
        .collect()
}

struct Vector {
    norm: i64,
    unit: Vec<i32>,
}

impl Vector {
    fn encode(row: &[f64], dimensions: usize) -> Result<Self> {
        ensure!(
            row.len() == dimensions && row.iter().all(|x| x.is_finite()),
            "expected a finite vector of the declared dimension"
        );
        let scale = row.iter().fold(0_f64, |m, x| m.max(x.abs()));
        if scale == 0. {
            return Ok(Self {
                norm: 0,
                unit: vec![],
            });
        }
        // Divide before squaring to avoid underflow and overflow. Round the
        // norm to 20 fraction bits to suppress jitter near unit magnitude.
        let length = row.iter().map(|x| (x / scale).powi(2)).sum::<f64>().sqrt();
        let norm = scale * length;
        ensure!(norm.is_finite(), "embedding length exceeds binary64 range");
        let code = |x: f64| ((x.to_bits() + (1 << 31)) >> 32) as i64;
        // Extend the exponent range down by 52 to distinguish subnormals.
        let norm = if norm.is_subnormal() {
            code(norm * (1_u64 << 52) as f64)
        } else {
            code(norm) + (52 << 20)
        };
        let unit = row
            .iter()
            .map(|x| ((x / scale / length) * Q as f64).round() as i32)
            .collect();
        Ok(Self { norm, unit })
    }

    // Absolute dot product <= 8192 * 2^30 * 1020 < 2^53.
    fn project(&self, w: &[i32]) -> i64 {
        self.unit
            .iter()
            .zip(w)
            .map(|(&x, &y)| i64::from(x) * i64::from(y))
            .sum()
    }
}

// Decimal strings preserve the full integer sums through JSON clients.
#[derive(Clone, Copy, Deserialize, Serialize, JsonSchema)]
#[serde(try_from = "String", into = "String")]
struct Total(i128);

impl TryFrom<String> for Total {
    type Error = std::num::ParseIntError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse().map(Self)
    }
}

impl From<Total> for String {
    fn from(value: Total) -> Self {
        value.0.to_string()
    }
}

/// One population or a set of disjoint shards. Counts and fixed-point
/// direction sums merge exactly, independent of input order or tree shape.
#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Summary {
    layout_id: String,
    shard_ids: Vec<String>,
    rows: u64,
    zero_vectors: u64,
    /// Counts strictly below and above sample_bounds. The first pair
    /// concerns norms, so its lower count includes every zero vector.
    outside: Vec<[u64; 2]>,
    norm_bins: Vec<u64>,
    projection_bins: Vec<Vec<u64>>,
    unit_sum_q30: Vec<Total>,
}

impl Summary {
    fn empty(layout: &Layout, shard_id: Option<String>) -> Result<Self> {
        ensure!(
            shard_id.as_deref().is_none_or(label),
            "invalid shard identifier"
        );
        Ok(Self {
            layout_id: layout.id.clone(),
            shard_ids: shard_id.into_iter().collect(),
            rows: 0,
            zero_vectors: 0,
            outside: vec![[0, 0]; layout.sample_bounds.len()],
            norm_bins: vec![0; layout.norm_cuts.len() + 1],
            projection_bins: layout
                .projection_cuts
                .iter()
                .map(|v| vec![0; v.len() + 1])
                .collect(),
            unit_sum_q30: vec![Total(0); layout.space.dimensions],
        })
    }

    fn observe(&mut self, layout: &Layout, weights: &[Vec<i32>], row: Vector) -> Result<()> {
        ensure!(self.rows < MAX_ROWS, "more than 2^53 vectors");
        self.rows += 1;
        let mut observe = |i: usize, x: i64, bins: &mut [u64], cuts: &[i64]| {
            let [lo, hi] = layout.sample_bounds[i];
            self.outside[i][0] += u64::from(x < lo);
            self.outside[i][1] += u64::from(x > hi);
            bins[cuts.partition_point(|&cut| cut <= x)] += 1;
        };
        observe(0, row.norm, &mut self.norm_bins, &layout.norm_cuts);
        if row.norm == 0 {
            self.zero_vectors += 1;
            return Ok(());
        }
        for (sum, &x) in self.unit_sum_q30.iter_mut().zip(&row.unit) {
            sum.0 += i128::from(x);
        }
        for (j, w) in weights.iter().enumerate() {
            observe(
                j + 1,
                row.project(w),
                &mut self.projection_bins[j],
                &layout.projection_cuts[j],
            );
        }
        Ok(())
    }

    fn validate(&self, layout: &Layout) -> Result<()> {
        ensure!(
            self.layout_id == layout.id
                && (1..=MAX_ROWS).contains(&self.rows)
                && self.zero_vectors <= self.rows
                && self.shard_ids.len() <= MAX_SHARDS
                && self.shard_ids.iter().all(|s| label(s))
                && self.shard_ids.windows(2).all(|w| w[0] < w[1]),
            "incompatible embedding summary, row count or shard identifiers"
        );
        let valid = self.rows - self.zero_vectors;
        ensure!(
            self.outside.len() == layout.sample_bounds.len()
                && self.projection_bins.len() == layout.projection_cuts.len(),
            "inconsistent number of embedding histograms or bounds"
        );
        let axes = std::iter::once((&self.norm_bins, &layout.norm_cuts))
            .chain(self.projection_bins.iter().zip(&layout.projection_cuts));
        for (i, (bins, cuts)) in axes.enumerate() {
            let expected = if i == 0 { self.rows } else { valid };
            ensure!(
                bins.len() == cuts.len() + 1
                    && bins.iter().map(|&n| u128::from(n)).sum::<u128>() == u128::from(expected)
                    && (i != 0 || bins[0] == self.zero_vectors),
                "invalid embedding histogram dimensions or totals"
            );
            // The norm histogram has a dedicated zero bin before the first
            // positive cut. A coincident bound must reproduce the bin total.
            let offset = usize::from(i == 0);
            let [low, high] = self.outside[i];
            let left = bins[..=offset].iter().sum::<u64>();
            let right = bins[cuts.len()];
            let [lo, hi] = layout.sample_bounds[i];
            ensure!(
                low <= left
                    && high <= right
                    && (i > 0 || low >= self.zero_vectors)
                    && (lo != cuts[offset] || low == left)
                    && (hi.saturating_add(1) != cuts[cuts.len() - 1] || high == right),
                "invalid counts outside embedding sample bounds"
            );
        }
        let bound = i128::from(valid) * Q;
        ensure!(
            self.unit_sum_q30.len() == layout.space.dimensions
                && self
                    .unit_sum_q30
                    .iter()
                    .all(|x| (-bound..=bound).contains(&x.0))
                && self.concentration().is_none_or(|c| c <= 1. + 5e-8),
            "invalid embedding centroid"
        );
        Ok(())
    }

    fn centroid(&self) -> impl Iterator<Item = f64> {
        let divisor = (self.rows - self.zero_vectors) as f64 * Q as f64;
        self.unit_sum_q30.iter().map(move |x| x.0 as f64 / divisor)
    }

    fn concentration(&self) -> Option<f64> {
        (self.rows > self.zero_vectors).then(|| self.centroid().map(|x| x * x).sum::<f64>().sqrt())
    }

    // Chance that two different nonzero rows land in the same bin on a
    // uniformly selected projection. Excluding self-pairs removes a 1/n floor.
    fn projection_bin_collision(&self) -> Option<f64> {
        let n = u128::from(self.rows - self.zero_vectors);
        (n >= 2).then(|| {
            let pairs: u128 = self
                .projection_bins
                .iter()
                .flatten()
                .map(|&b| u128::from(b) * u128::from(b.saturating_sub(1)))
                .sum();
            pairs as f64 / (self.projection_bins.len() as u128 * n * (n - 1)) as f64
        })
    }

    fn merge(layout: &Layout, shards: Vec<Self>) -> Result<Self> {
        ensure!(
            (1..=MAX_SHARDS).contains(&shards.len()),
            "expected 1..1024 shards"
        );
        let mut out = Self::empty(layout, None)?;
        let mut ids = BTreeSet::new();
        for shard in shards {
            shard.validate(layout)?;
            ensure!(
                !shard.shard_ids.is_empty()
                    && ids.len() + shard.shard_ids.len() <= MAX_SHARDS
                    && shard.shard_ids.into_iter().all(|id| ids.insert(id)),
                "expected 1..1024 distinct original shard identifiers"
            );
            out.rows += shard.rows;
            ensure!(
                out.rows <= MAX_ROWS,
                "merged embedding summary exceeds 2^53 vectors"
            );
            out.zero_vectors += shard.zero_vectors;
            for (a, b) in out
                .norm_bins
                .iter_mut()
                .chain(out.projection_bins.iter_mut().flatten())
                .chain(out.outside.iter_mut().flatten())
                .zip(
                    shard
                        .norm_bins
                        .iter()
                        .chain(shard.projection_bins.iter().flatten())
                        .chain(shard.outside.iter().flatten()),
                )
            {
                *a += b;
            }
            for (a, b) in out.unit_sum_q30.iter_mut().zip(shard.unit_sum_q30) {
                a.0 += b.0;
            }
        }
        out.shard_ids = ids.into_iter().collect();
        Ok(out)
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingProfile {
    layout: Layout,
    /// Attest the observed encoder identity on every request.
    space: Space,
    /// Supply vectors or shards, never both.
    #[serde(default, deserialize_with = "vectors")]
    vectors: Option<Vec<Vec<f64>>>,
    /// Name raw input if it will be merged later.
    shard_id: Option<String>,
    shards: Option<Vec<Summary>>,
    /// Required true when merging. The source job must verify non-overlap.
    disjoint: Option<bool>,
}

impl EmbeddingProfile {
    fn check(&self) -> Result<()> {
        self.layout.validate()?;
        ensure!(self.layout.space == self.space, "embedding space changed");
        Ok(())
    }

    pub fn run(self) -> Result<Summary> {
        self.check()?;
        match (self.vectors, self.shards) {
            (Some(rows), None) if self.disjoint.is_none() => {
                self.space.validate_inline(&rows)?;
                let weights = directions(
                    self.layout.seed,
                    self.layout.projection_cuts.len(),
                    self.space.dimensions,
                );
                let mut summary = Summary::empty(&self.layout, self.shard_id)?;
                for row in rows {
                    summary.observe(
                        &self.layout,
                        &weights,
                        Vector::encode(&row, self.space.dimensions)?,
                    )?;
                }
                Ok(summary)
            }
            (None, Some(shards)) if self.disjoint == Some(true) && self.shard_id.is_none() => {
                Summary::merge(&self.layout, shards)
            }
            _ => anyhow::bail!(
                "provide vectors with optional shard_id, or shards with disjoint=true"
            ),
        }
    }
}

/// Compare magnitude across all rows and directions across nonzero vectors.
/// Each side needs at least one nonzero vector to compare directions and
/// two to compare bin collisions. Unsupported scores are null. Zero rates
/// and length gaps remain available even when no direction can be measured.
/// Scores are descriptive evidence, without thresholds or p-values.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingCompare {
    layout: Layout,
    reference: Summary,
    current: Summary,
}

fn ks(a: &[u64], b: &[u64], n: u64, m: u64, outer_a: [u64; 2], outer_b: [u64; 2]) -> f64 {
    let (mut left, mut right, mut max) = (0, 0, 0_f64);
    for (&x, &y) in a.iter().zip(b) {
        left += x;
        right += y;
        max = max.max(crate::share_change(left, n, right, m).abs());
    }
    // Extrema are extra CDF probes. Keep histogram resolution unchanged.
    for (l, r) in outer_a.into_iter().zip(outer_b) {
        max = max.max(crate::share_change(l, n, r, m).abs());
    }
    max
}

impl EmbeddingCompare {
    pub fn run(self) -> Result<serde_json::Value> {
        self.layout.validate()?;
        let (a, b) = (self.reference, self.current);
        a.validate(&self.layout)?;
        b.validate(&self.layout)?;
        let context = crate::wap::digest((&self.layout.id, crate::wap::digest(&a)?, b.rows))?;
        let n = a.rows - a.zero_vectors;
        let m = b.rows - b.zero_vectors;
        let ca = a.concentration().map(|c| c.min(1.));
        let cb = b.concentration().map(|c| c.min(1.));
        let pa = a.projection_bin_collision();
        let pb = b.projection_bin_collision();
        let mut mean = None;
        let mut peak = None;
        let mut peak_index = None;
        let mut distance = None;
        if n > 0 && m > 0 {
            let mut total = 0.;
            for (i, (x, y)) in a.projection_bins.iter().zip(&b.projection_bins).enumerate() {
                let gap = ks(x, y, n, m, a.outside[i + 1], b.outside[i + 1]);
                total += gap;
                if peak.is_none_or(|best| gap > best) {
                    peak = Some(gap);
                    peak_index = Some(i);
                }
            }
            mean = Some(total / a.projection_bins.len() as f64);
            distance = Some(
                a.centroid()
                    .zip(b.centroid())
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    .min(2.),
            );
        }
        let zero_delta = crate::share_change(a.zero_vectors, a.rows, b.zero_vectors, b.rows);
        let norm = ks(
            &a.norm_bins,
            &b.norm_bins,
            a.rows,
            b.rows,
            a.outside[0],
            b.outside[0],
        );
        let concentration_delta = ca.zip(cb).map(|(x, y)| y - x);
        let collision_delta = pa.zip(pb).map(|(x, y)| y - x);
        Ok(serde_json::json!({
            "advisory_only":true,
            "context":context,
            "direction_support":{
                "reference_nonzero":n,"current_nonzero":m,
                "reference_all_zero":n==0,"current_all_zero":m==0,
                "directions_comparable":n>0 && m>0,
                "bin_collision_comparable":n>=2 && m>=2
            },
            "scores":{
                "norm_ks":norm,"projection_mean_ks":mean,"projection_max_ks":peak,
                "centroid_l2":distance,
                "abs_concentration_delta":concentration_delta.map(f64::abs),
                "abs_zero_rate_delta":zero_delta.abs(),
                "abs_projection_collision_delta":collision_delta.map(f64::abs)
            },
            "reference_rows":a.rows,"current_rows":b.rows,
            "reference_zero_vectors":a.zero_vectors,"current_zero_vectors":b.zero_vectors,
            "zero_rate_delta":zero_delta,"norm_ks":norm,
            "projection_mean_ks":mean,"projection_max_ks":peak,"peak_projection":peak_index,
            "centroid_l2":distance,
            "reference_concentration":ca,"current_concentration":cb,
            "concentration_delta":concentration_delta,
            "reference_projection_bin_collision":pa,"current_projection_bin_collision":pb,
            "projection_bin_collision_delta":collision_delta
        }))
    }
}
