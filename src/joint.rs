//! Compare two cross-tabs and fit a common association across periods.
//! See research/joint.md for the model, support rules and interpretation.
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

const MAX_AXIS: usize = 32;
const MIN_FITTED: f64 = 5.;
const MAX_SWEEPS: usize = 256;
const TOL: f64 = 1e-10;

/// The same two axis dictionaries apply to both periods. Use stable opaque labels.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    /// Ordered levels of field A. Between 2 and 32 unique labels.
    pub rows: Vec<String>,
    /// Ordered levels of field B. Between 2 and 32 unique labels.
    pub columns: Vec<String>,
    /// Complete count matrix indexed by [row][column].
    pub reference: Vec<Vec<u64>>,
    /// Complete count matrix in precisely the same order and population.
    pub current: Vec<Vec<u64>>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub reference_n: u64,
    pub current_n: u64,
    pub joint_tv: f64,
    pub row_tv: f64,
    pub column_tv: f64,
    pub raw_changes: Vec<Change>,
    pub status: &'static str,
    pub association: Option<Association>,
}

#[derive(Debug, Serialize)]
pub struct Association {
    pub sweeps: usize,
    pub minimum_expected: f64,
    /// Sum of the two observed-to-fitted total variation distances.
    pub residual_tv_sum: f64,
    pub residual_changes: Vec<Change>,
}

#[derive(Debug, Serialize)]
pub struct Change {
    pub row: String,
    pub column: String,
    pub reference_count: u64,
    pub current_count: u64,
    /// Current minus reference as percentage points of each table's mass.
    pub delta_pp: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fit: Option<CellFit>,
}

#[derive(Debug, Serialize)]
pub struct CellFit {
    pub reference_expected: f64,
    pub current_expected: f64,
    /// Observed change minus fitted change in percentage points.
    pub residual_pp: f64,
}

struct Table {
    n: f64,
    cells: Vec<f64>,
    rows: Vec<f64>,
    cols: Vec<f64>,
}

fn check_axis(labels: &[String]) -> Result<()> {
    ensure!(
        (2..=MAX_AXIS).contains(&labels.len())
            && labels
                .iter()
                .all(|s| !s.trim().is_empty() && s.len() <= 128)
            && labels.iter().collect::<HashSet<_>>().len() == labels.len(),
        "each axis requires 2..32 distinct nonblank labels of at most 128 bytes"
    );
    Ok(())
}

impl Table {
    fn new(matrix: &[Vec<u64>], nr: usize, nc: usize) -> Result<Self> {
        ensure!(
            matrix.len() == nr && matrix.iter().all(|r| r.len() == nc),
            "matrix dimensions must match the supplied axes"
        );
        let n: u128 = matrix.iter().flatten().copied().map(u128::from).sum();
        ensure!(
            (1..=1_u128 << 53).contains(&n),
            "need 1..2^53 rows per table"
        );
        let mut cols = vec![0.; nc];
        let mut rows = vec![0.; nr];
        let mut cells = Vec::with_capacity(nr * nc);
        for (i, row) in matrix.iter().enumerate() {
            for (j, &count) in row.iter().enumerate() {
                cols[j] += count as f64;
                rows[i] += count as f64;
                cells.push(count as f64);
            }
        }
        Ok(Self {
            n: n as f64,
            cells,
            rows,
            cols,
        })
    }

    // Alternate period-by-row and period-by-column constraints.
    fn rake(&self, fit: &mut [f64]) {
        let nc = self.cols.len();
        for (row, &target) in fit.chunks_exact_mut(nc).zip(&self.rows) {
            let k = target / row.iter().sum::<f64>();
            for x in row {
                *x *= k;
            }
        }
        for (j, &target) in self.cols.iter().enumerate() {
            let k = target / fit[j..].iter().step_by(nc).sum::<f64>();
            for x in fit[j..].iter_mut().step_by(nc) {
                *x *= k;
            }
        }
    }

    fn matches(&self, fit: &[f64]) -> bool {
        let nc = self.cols.len();
        fit.chunks_exact(nc)
            .zip(&self.rows)
            .all(|(row, &target)| (row.iter().sum::<f64>() - target).abs() <= TOL * target)
            && self.cols.iter().enumerate().all(|(j, &target)| {
                (fit[j..].iter().step_by(nc).sum::<f64>() - target).abs() <= TOL * target
            })
    }
}

fn tv(a: &[f64], b: &[f64], na: f64, nb: f64) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x / na - y / nb).abs())
        .sum::<f64>()
        / 2.
}

impl Joint {
    pub fn run(self) -> Result<Report> {
        check_axis(&self.rows)?;
        check_axis(&self.columns)?;
        let nr = self.rows.len();
        let nc = self.columns.len();
        let a = Table::new(&self.reference, nr, nc)?;
        let b = Table::new(&self.current, nr, nc)?;
        ensure!(
            a.n as u64 + b.n as u64 <= 1 << 53,
            "combined sample exceeds 2^53"
        );
        let mut out = Report {
            reference_n: a.n as u64,
            current_n: b.n as u64,
            joint_tv: tv(&a.cells, &b.cells, a.n, b.n),
            row_tv: tv(&a.rows, &b.rows, a.n, b.n),
            column_tv: tv(&a.cols, &b.cols, a.n, b.n),
            raw_changes: self.rank(&a, &b, None),
            status: "unsupported_margin",
            association: None,
        };
        if [&a, &b]
            .iter()
            .any(|t| t.rows.contains(&0.) || t.cols.contains(&0.))
        {
            return Ok(out);
        }
        let pooled: Vec<_> = a.cells.iter().zip(&b.cells).map(|(x, y)| x + y).collect();
        if pooled.contains(&0.) {
            out.status = "unsupported_pair";
            return Ok(out);
        }
        // Starting with equal weights and using only two-way factors keeps
        // the period-by-row-by-column interaction zero throughout fitting.
        let mut left = vec![1.; pooled.len()];
        let mut right = left.clone();
        out.status = "non_convergent";
        for sweeps in 1..=MAX_SWEEPS {
            a.rake(&mut left);
            b.rake(&mut right);
            // Restore pooled cell totals across periods.
            for ((x, y), total) in left.iter_mut().zip(&mut right).zip(&pooled) {
                let scale = total / (*x + *y);
                *x *= scale;
                *y *= scale;
            }
            if left
                .iter()
                .chain(&right)
                .any(|x| !x.is_finite() || *x <= 0.)
            {
                break;
            }
            if a.matches(&left) && b.matches(&right) {
                let minimum_expected = left
                    .iter()
                    .chain(&right)
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                if minimum_expected < MIN_FITTED - TOL {
                    out.status = "sparse_fit";
                    break;
                }
                out.status = "fitted";
                out.association = Some(Association {
                    sweeps,
                    minimum_expected,
                    residual_tv_sum: tv(&a.cells, &left, a.n, a.n) + tv(&b.cells, &right, b.n, b.n),
                    residual_changes: self.rank(&a, &b, Some((&left, &right))),
                });
                break;
            }
        }
        Ok(out)
    }

    // Rank only meaningful changes above numerical noise. Ties retain row-major order.
    fn rank(&self, a: &Table, b: &Table, fit: Option<(&[f64], &[f64])>) -> Vec<Change> {
        let nc = self.columns.len();
        let mut changes = Vec::new();
        for (k, (&x, &y)) in a.cells.iter().zip(&b.cells).enumerate() {
            let delta_pp = 100. * (y / b.n - x / a.n);
            let adjusted = fit.map(|(u, v)| CellFit {
                reference_expected: u[k],
                current_expected: v[k],
                residual_pp: delta_pp - 100. * (v[k] / b.n - u[k] / a.n),
            });
            let score = adjusted.as_ref().map_or(delta_pp, |f| f.residual_pp).abs();
            if score > 100. * TOL {
                changes.push((score, k, delta_pp, adjusted));
            }
        }
        changes.sort_by(|a, b| b.0.total_cmp(&a.0));
        changes
            .into_iter()
            .take(5)
            .map(|(_, k, delta_pp, fit)| Change {
                row: self.rows[k / nc].clone(),
                column: self.columns[k % nc].clone(),
                reference_count: self.reference[k / nc][k % nc],
                current_count: self.current[k / nc][k % nc],
                delta_pp,
                fit,
            })
            .collect()
    }
}
