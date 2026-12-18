//! Measure how much distribution movement a frozen histogram can hide.
//! cargo run --locked --example resolution -- [path/to/original/sketchy]
use anyhow::{Context, Result, ensure};
use sketchy::{Counts, Evidence, Layout, Policy, compare};
use std::{fmt::Write, path::Path};

/// Use the entire support, moving both samples past ties together.
/// The maximum is identical for < and <= over all real thresholds.
fn exact(a: &[f64], b: &[f64]) -> f64 {
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    a.sort_unstable_by(f64::total_cmp);
    b.sort_unstable_by(f64::total_cmp);
    let (mut i, mut j, mut best) = (0, 0, 0.0_f64);
    while i < a.len() || j < b.len() {
        let x = a
            .get(i)
            .unwrap_or(&f64::INFINITY)
            .min(*b.get(j).unwrap_or(&f64::INFINITY));
        while i < a.len() && a[i] <= x {
            i += 1;
        }
        while j < b.len() && b[j] <= x {
            j += 1;
        }
        best = best.max((i as f64 / a.len() as f64 - j as f64 / b.len() as f64).abs());
    }
    best
}

fn profile(layout: &Layout, values: &[f64]) -> Result<Counts> {
    let mut csv = format!("{}\n", layout.column);
    for x in values {
        writeln!(csv, "{x}")?;
    }
    layout.profile(csv.as_bytes())
}

fn study(case: &str, a: &[f64], b: &[f64], cuts: Vec<f64>) -> Result<Evidence> {
    let layout = Layout {
        column: "UnitPrice".into(),
        cuts,
        levels: vec![],
    };
    let (p, q) = (profile(&layout, a)?, profile(&layout, b)?);
    let evidence = compare(&layout, &p, 1, &q)?;
    let lo = evidence.shape.context("no valid rows")?;
    let hi = evidence
        .shape_upper_bound
        .context("missing numeric bound")?;
    let full = exact(a, b);
    ensure!(lo <= full && full <= hi, "inconsistent bounds");
    let cut = evidence
        .largest_change
        .as_ref()
        .and_then(|c| c.below)
        .map_or_else(|| "-".to_string(), |c| c.to_string());
    println!(
        "{case} {} {} {} {:.4} {:.4} {:.4} {cut} {}",
        a.len(),
        b.len(),
        p.bins.len(),
        lo * 100.,
        full * 100.,
        hi * 100.,
        evidence.refine_bin.context("missing bin")?
    );
    Ok(evidence)
}

fn load(path: &Path) -> Result<Vec<f64>> {
    // Only the numeric field needs UTF-8 in the historical files.
    let mut reader = csv::Reader::from_path(path)?;
    let column = reader
        .byte_headers()?
        .iter()
        .position(|s| s == b"UnitPrice")
        .context("no UnitPrice column")?;
    reader
        .byte_records()
        .map(|record| {
            let x = std::str::from_utf8(&record?[column])?.parse::<f64>()?;
            ensure!(x.is_finite(), "nonfinite price");
            Ok(x)
        })
        .collect()
}

fn main() -> Result<()> {
    let prices = |special| {
        (0..9300)
            .map(|i| (i * 10000 / 9300) as f64)
            .chain(std::iter::repeat_n(special, 700))
            .collect::<Vec<_>>()
    };
    let a = prices(410.);
    let b = prices(485.);
    println!("case n_ref n_now bins measured_pp exact_pp upper_pp peak_cut refine_bin");
    for bins in [10, 20, 100, 200, 1000] {
        let mut cuts: Vec<_> = (1..bins).map(|i| (10000 / bins * i) as f64).collect();
        let first = study("shift_cents", &a, &b, cuts.clone())?;
        if bins == 100 {
            let i = first.refine_bin.context("missing bin")?;
            ensure!(i > 0 && i < cuts.len(), "example requires a bounded bin");
            cuts.insert(i, (cuts[i - 1] + cuts[i]) / 2.);
            let second = study("refined_cents", &a, &b, cuts)?;
            ensure!(
                first.shape.unwrap() < 0.05
                    && first.shape_upper_bound.unwrap() >= 0.05
                    && second.shape.unwrap() >= 0.05,
                "expected one refinement to resolve the example"
            );
        }
    }
    study("target_cents", &a, &b, vec![450.])?;
    study("same_cents", &a, &a, vec![450.])?;
    study(
        "same_diffuse",
        &a[..9300],
        &a[..9300],
        (1..100).map(|i| (100 * i) as f64).collect(),
    )?;
    if let Some(path) = std::env::args_os().nth(1) {
        let root = Path::new(&path);
        let mut a = load(&root.join("OnlineRetail.csv"))?;
        let b = load(&root.join("different.csv"))?;
        ensure!((a.len(), b.len()) == (999, 971), "unexpected retail files");
        let plan: Policy = serde_json::from_str(include_str!("price.json"))?;
        study("retail_policy", &a, &b, plan.layout.cuts)?;
        a.sort_unstable_by(f64::total_cmp);
        for n in [10, 50, 100, 500] {
            let mut cuts = (1..n)
                .map(|i| a[(i * a.len()).div_ceil(n) - 1])
                .collect::<Vec<_>>();
            cuts.dedup();
            study(&format!("retail_q{n}"), &a, &b, cuts)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_and_unequal_samples_including_tails() -> Result<()> {
        let layout = Layout {
            column: "price".into(),
            cuts: vec![0., 2.],
            levels: vec![],
        };
        let mut cases = vec![];
        for mask in 1..243 {
            let mut code = mask;
            let mut values = vec![];
            for x in [-1., 0., 1., 2., 3.] {
                values.extend(std::iter::repeat_n(x, code % 3));
                code /= 3;
            }
            // Relocate each value within its bin to attain both extreme orderings.
            let left: Vec<_> = values
                .iter()
                .map(|&x| {
                    if x < 0. {
                        -2.
                    } else if x < 2. {
                        0.
                    } else {
                        2.
                    }
                })
                .collect();
            let right: Vec<_> = left.iter().map(|&x| x + 1.).collect();
            cases.push((profile(&layout, &values)?, values, left, right));
        }
        for (p, a, a_left, a_right) in &cases {
            for (q, b, b_left, b_right) in &cases {
                let result = compare(&layout, p, 1, q)?;
                let truth = exact(a, b);
                let bound = result.shape_upper_bound.unwrap();
                assert!(result.shape.unwrap() <= truth && truth <= bound);
                let worst = exact(a_left, b_right).max(exact(a_right, b_left));
                assert!(worst <= bound && bound - worst <= 4. * f64::EPSILON);
            }
        }
        Ok(())
    }
}
