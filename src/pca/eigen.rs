//! Principal directions via one-sided Jacobi SVD (at most 32 features).
//! Rows of the returned basis are the principal directions.
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Axis {
    pub eigenvalue: f64,
    pub loadings: Vec<f64>,
}

pub(super) fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// Check the complete basis on both fit and restore. A standardized feature
/// has unit variance, so every diagonal of V Λ Vᵀ must also equal one.
pub(super) fn valid(axes: &[Axis], d: usize) -> bool {
    axes.len() == d
        && axes
            .iter()
            .all(|a| a.eigenvalue.is_finite() && a.eigenvalue >= 0. && a.loadings.len() == d)
        && axes.windows(2).all(|a| a[0].eigenvalue >= a[1].eigenvalue)
        && axes.iter().enumerate().all(|(i, a)| {
            let diagonal: f64 = axes
                .iter()
                .map(|b| b.eigenvalue * b.loadings[i].powi(2))
                .sum();
            (diagonal - 1.).abs() < 1e-9
                && axes.iter().enumerate().all(|(j, b)| {
                    let expected = if i == j { 1. } else { 0. };
                    (dot(&a.loadings, &b.loadings) - expected).abs() < 1e-10
                })
        })
}

pub(super) fn decompose(mut columns: Vec<Vec<f64>>) -> Result<Vec<Axis>> {
    let d = columns.len();
    let df = (columns[0].len() - 1) as f64;
    let original: Vec<Vec<_>> = columns
        .iter()
        .map(|x| columns.iter().map(|y| dot(x, y) / df).collect())
        .collect();
    let mut norms: Vec<_> = columns.iter().map(|x| dot(x, x)).collect();
    let mut basis = vec![vec![0.; d]; d];
    for (i, u) in basis.iter_mut().enumerate() {
        u[i] = 1.;
    }
    // One-sided cyclic Jacobi. Rotating the observations directly preserves
    // small residual directions that are poorly resolved in the Gram matrix.
    // Verify each resulting eigenpair against the original correlation matrix.
    for _ in 0..64 {
        let mut converged = true;
        for p in 0..d {
            for q in p + 1..d {
                let [left, right] = columns.get_disjoint_mut([p, q]).unwrap();
                let off = dot(left, right);
                let scale = (norms[p] * norms[q]).sqrt();
                // Relative orthogonality, with an absolute floor for null axes.
                if off.abs() <= 1e-13 * scale.max(1e-12 * df) {
                    continue;
                }
                converged = false;
                let tau = (norms[q] - norms[p]) / (2. * off);
                let t = tau.signum() / (tau.abs() + tau.hypot(1.));
                let c = (1. + t * t).sqrt().recip();
                let s = c * t;
                let rotate = |x, y| (c * x - s * y, s * x + c * y);
                let (mut norm_p, mut norm_q) = (0., 0.);
                for (x, y) in left.iter_mut().zip(right) {
                    (*x, *y) = rotate(*x, *y);
                    norm_p += *x * *x;
                    norm_q += *y * *y;
                }
                norms[p] = norm_p;
                norms[q] = norm_q;
                for j in 0..d {
                    (basis[p][j], basis[q][j]) = rotate(basis[p][j], basis[q][j]);
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut axes = Vec::with_capacity(d);
    for (i, mut v) in basis.into_iter().enumerate() {
        // Fix a reproducible sign for display and stable checkpoint serialization.
        let pivot = v.iter().max_by(|a, b| a.abs().total_cmp(&b.abs())).unwrap();
        let sign = pivot.signum();
        for x in &mut v {
            *x = if *x == 0. { 0. } else { *x * sign };
        }
        let lambda = norms[i] / df;
        ensure!(
            lambda.is_finite()
                && original
                    .iter()
                    .zip(&v)
                    .all(|(row, vi)| { (dot(row, &v) - lambda * vi).abs() < 1e-10 }),
            "unstable PCA eigenpair"
        );
        axes.push(Axis {
            eigenvalue: lambda,
            loadings: v,
        });
    }
    axes.sort_by(|a, b| b.eigenvalue.total_cmp(&a.eigenvalue));
    ensure!(valid(&axes, d), "unstable PCA eigenspace");
    Ok(axes)
}
