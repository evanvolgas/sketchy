//! Fit fixed histogram boundaries from approved data. For large files use
//! a deterministic reservoir for cuts and a verified second pass for counts.
use super::{EmbeddingProfile, Layout, Rng, Space, Summary, Vector, directions};
use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{BufRead, Read, Seek, SeekFrom};

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingFit {
    space: Space,
    /// Trusted reference rows only. Never include the candidate.
    #[serde(deserialize_with = "super::vectors")]
    vectors: Vec<Vec<f64>>,
    shard_id: Option<String>,
    #[serde(default)]
    seed: u32,
    /// Default 32, range 1..128.
    projections: Option<usize>,
    /// Maximum bins per histogram, default 16, range 4..64.
    bins: Option<usize>,
}

fn cuts(mut values: Vec<i64>, bins: usize) -> (Vec<i64>, [i64; 2]) {
    values.sort_unstable();
    let mut cuts: Vec<_> = (1..bins).map(|k| values[k * values.len() / bins]).collect();
    cuts.dedup();
    // When values repeat, spend spare bins distinguishing the exact value
    // from changes on either side. In particular a fixed norm can drift up.
    if 2 * cuts.len() < bins {
        for i in 0..cuts.len() {
            cuts.push(cuts[i] + 1);
        }
        cuts.sort_unstable();
        cuts.dedup();
    }
    (cuts, [values[0], values[values.len() - 1]])
}

impl EmbeddingFit {
    fn check(&self) -> Result<()> {
        self.space.validate()?;
        ensure!(
            (1..=128).contains(&self.projections.unwrap_or(32))
                && (4..=64).contains(&self.bins.unwrap_or(16)),
            "expected 1..128 projections and 4..64 bins"
        );
        Ok(())
    }

    fn prepare(self, sample: &[Vector]) -> Result<(Layout, Vec<Vec<i32>>, Summary)> {
        let weights = directions(
            self.seed,
            self.projections.unwrap_or(32),
            self.space.dimensions,
        );
        let bins = self.bins.unwrap_or(16);
        let nonzero = || sample.iter().filter(|v| v.norm > 0);
        ensure!(
            nonzero().next().is_some(),
            "embedding cut sample needs at least one nonzero vector"
        );
        let (mut norm_cuts, norm_bounds) = cuts(nonzero().map(|v| v.norm).collect(), bins - 1);
        norm_cuts.insert(0, 1); // Reserve the first bin for zero vectors.
        let (projection_cuts, mut sample_bounds): (Vec<_>, Vec<_>) = weights
            .iter()
            .map(|w| cuts(nonzero().map(|v| v.project(w)).collect(), bins))
            .unzip();
        sample_bounds.insert(0, norm_bounds);
        let mut layout = Layout {
            version: 1,
            space: self.space,
            seed: self.seed,
            norm_cuts,
            projection_cuts,
            sample_bounds,
            id: String::new(),
        };
        layout.id = layout.digest()?;
        let summary = Summary::empty(&layout, self.shard_id)?;
        Ok((layout, weights, summary))
    }

    pub fn run(mut self) -> Result<Value> {
        self.check()?;
        self.space.validate_inline(&self.vectors)?;
        let sample = std::mem::take(&mut self.vectors)
            .into_iter()
            .map(|row| Vector::encode(&row, self.space.dimensions))
            .collect::<Result<Vec<_>>>()?;
        let (layout, weights, mut reference) = self.prepare(&sample)?;
        for row in sample {
            reference.observe(&layout, &weights, row)?;
        }
        Ok(json!({"layout":layout,"reference":reference,"cut_sample_rows":reference.rows}))
    }
}

fn scan(
    mut input: impl BufRead,
    dimensions: usize,
    mut observe: impl FnMut(u64, Vector) -> Result<()>,
) -> Result<[u8; 32]> {
    const MAX_LINE: u64 = 256 * 1024;
    let mut hash = Sha256::new();
    let mut line = Vec::new();
    let mut rows = 0;
    loop {
        line.clear();
        if input
            .by_ref()
            .take(MAX_LINE + 1)
            .read_until(b'\n', &mut line)?
            == 0
        {
            break;
        }
        rows += 1;
        ensure!(rows <= super::MAX_ROWS, "more than 2^53 vectors");
        ensure!(
            line.len() as u64 <= MAX_LINE,
            "embedding line {rows} exceeds 256 KiB"
        );
        hash.update(&line);
        let values: Vec<f64> = serde_json::from_slice(&line)
            .map_err(|_| anyhow::anyhow!("expected a numeric array at embedding line {rows}"))?;
        let row = Vector::encode(&values, dimensions)
            .with_context(|| format!("embedding line {rows}"))?;
        observe(rows, row)?;
    }
    ensure!(rows > 0, "empty embedding file");
    Ok(hash.finalize().into())
}

/// Read one numeric array per line with the embedding_fit options excluding
/// vectors. Use at most 32768 rows or 4194304 components to choose cuts.
pub fn fit_jsonl(mut input: impl BufRead + Seek, mut options: Value) -> Result<Value> {
    let obj = options
        .as_object_mut()
        .context("expected embedding fit options")?;
    ensure!(
        obj.insert("vectors".into(), json!([])).is_none(),
        "vectors must come from the file"
    );
    let fit: EmbeddingFit = serde_json::from_value(options)?;
    fit.check()?;
    let dimensions = fit.space.dimensions;
    let limit = 32768.min((1 << 22) / dimensions);
    let mut sample = Vec::new();
    let mut rng = Rng(!u64::from(fit.seed));
    let start = input.stream_position()?;
    let before = scan(&mut input, dimensions, |n, row| {
        if sample.len() < limit {
            sample.push(row);
        } else {
            let index = (u128::from(rng.next()) * u128::from(n)) >> 64;
            if index < limit as u128 {
                sample[index as usize] = row;
            }
        }
        Ok(())
    })?;
    let (layout, weights, mut reference) = fit.prepare(&sample)?;
    let cut_sample_rows = sample.len();
    drop(sample);
    input.seek(SeekFrom::Start(start))?;
    let after = scan(input, dimensions, |_, row| {
        reference.observe(&layout, &weights, row)
    })?;
    ensure!(before == after, "embedding file changed during fit");
    Ok(json!({"layout":layout,"reference":reference,"cut_sample_rows":cut_sample_rows}))
}

/// Stream a single set of rows with the embedding_profile options excluding
/// vectors, shards and disjoint. Work space is independent of the row count.
pub fn profile_jsonl(input: impl BufRead, options: Value) -> Result<Value> {
    ensure!(
        ["vectors", "shards", "disjoint"]
            .iter()
            .all(|k| options.get(k).is_none()),
        "provide layout, space and optional shard_id only"
    );
    let request: EmbeddingProfile = serde_json::from_value(options)?;
    request.check()?;
    let layout = request.layout;
    let weights = directions(
        layout.seed,
        layout.projection_cuts.len(),
        layout.space.dimensions,
    );
    let mut summary = Summary::empty(&layout, request.shard_id)?;
    scan(input, layout.space.dimensions, |_, row| {
        summary.observe(&layout, &weights, row)
    })?;
    Ok(serde_json::to_value(summary)?)
}
