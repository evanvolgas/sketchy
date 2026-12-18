use serde_json::{Value, json};
use sketchy::joint::{Joint, Report};

fn pair(reference: Value, current: Value) -> Joint {
    serde_json::from_value(json!({
        "rows":["A","B"],"columns":["X","Y"],"reference":reference,"current":current
    }))
    .unwrap()
}

fn close(x: f64, expected: f64) {
    assert!((x - expected).abs() < 1e-8, "{x} != {expected}");
}

#[test]
fn relationship_reverses_without_changing_either_histogram() {
    let r = pair(json!([[90, 10], [10, 90]]), json!([[10, 90], [90, 10]]))
        .run()
        .unwrap();
    assert_eq!(r.status, "fitted");
    close(r.row_tv, 0.);
    close(r.column_tv, 0.);
    close(r.joint_tv, 0.8);
    let fit = r.association.unwrap();
    close(fit.residual_tv_sum, 0.8);
    assert_eq!(fit.residual_changes.len(), 4);
    let cell = &fit.residual_changes[0];
    assert_eq!((&cell.row[..], &cell.column[..]), ("A", "X"));
    close(cell.delta_pp, -40.);
    let explanation = cell.fit.as_ref().unwrap();
    close(explanation.reference_expected, 50.);
    close(explanation.current_expected, 50.);
    close(explanation.residual_pp, -40.);
}

#[test]
fn deterministic_mapping_to_scrambled_join_with_zero_cells() {
    let r = pair(json!([[100, 0], [0, 100]]), json!([[100, 100], [100, 100]]))
        .run()
        .unwrap();
    close(r.row_tv, 0.);
    close(r.column_tv, 0.);
    close(r.association.unwrap().residual_tv_sum, 0.5);
}

#[test]
fn unequal_margins_shared_nontrivial_odds_ratios() {
    // Current = diag(2,3) x reference x diag(3,1,2).
    let r = Joint {
        rows: vec!["A".into(), "B".into()],
        columns: vec!["X".into(), "Y".into(), "Z".into()],
        reference: vec![vec![40, 10, 20], vec![10, 50, 10]],
        current: vec![vec![240, 20, 80], vec![90, 150, 60]],
    }
    .run()
    .unwrap();
    assert!(r.joint_tv > 0.1 && r.row_tv > 0.02 && r.column_tv > 0.1);
    let fit = r.association.unwrap();
    close(fit.residual_tv_sum, 0.);
    assert!(fit.residual_changes.is_empty());
}

#[test]
fn changing_table_size_alone_is_not_shape_drift() {
    let r = pair(json!([[90, 10], [10, 90]]), json!([[270, 30], [30, 270]]))
        .run()
        .unwrap();
    close(r.joint_tv, 0.);
    assert!(r.raw_changes.is_empty());
    close(r.association.unwrap().residual_tv_sum, 0.);
}

#[test]
fn symmetric_in_time_and_cell_residuals_use_both_denominators() {
    let left = json!([[80, 20], [30, 70]]);
    let right = json!([[80, 310], [140, 70]]);
    let compare = |r: Report| {
        let fit = r.association.unwrap();
        let residuals: Vec<_> = fit
            .residual_changes
            .iter()
            .map(|c| {
                let f = c.fit.as_ref().unwrap();
                close(
                    f.reference_expected + f.current_expected,
                    (c.reference_count + c.current_count) as f64,
                );
                f.residual_pp
            })
            .collect();
        close(residuals.iter().sum::<f64>(), 0.);
        close(
            residuals.iter().map(|x| x.abs()).sum::<f64>() / 200.,
            fit.residual_tv_sum,
        );
        fit.residual_tv_sum
    };
    let fwd = compare(pair(left.clone(), right.clone()).run().unwrap());
    let rev = compare(pair(right, left).run().unwrap());
    assert!(fwd > 0.2);
    close(fwd, rev);
}

#[test]
fn sparse_evidence_preserves_raw_diagnostics() {
    for (a, b, status) in [
        (
            json!([[0, 0], [40, 40]]),
            json!([[10, 10], [20, 20]]),
            "unsupported_margin",
        ),
        (
            json!([[0, 50], [40, 10]]),
            json!([[0, 100], [70, 30]]),
            "unsupported_pair",
        ),
        (
            json!([[2, 1], [1, 2]]),
            json!([[1, 2], [2, 1]]),
            "sparse_fit",
        ),
    ] {
        let r = pair(a, b).run().unwrap();
        assert_eq!(r.status, status);
        assert!(r.association.is_none());
        assert!(r.joint_tv > 0.);
        assert!(!r.raw_changes.is_empty());
    }
}

#[test]
fn reject_malformed_or_ambiguous_input() {
    let matrix = json!([[1, 2], [3, 4]]);
    for bad in [
        json!([]),
        json!([[1, 2], [3]]),
        json!([[1], [3]]),
        json!([[0, 0], [0, 0]]),
        json!([[u64::MAX, 1], [1, 1]]),
        json!([[1_u64 << 53, 0], [0, 0]]),
    ] {
        assert!(pair(bad, matrix.clone()).run().is_err());
    }
    for labels in [vec!["X", "X"], vec![" ", "Z"], vec!["x"; 33]] {
        let mut input = pair(matrix.clone(), matrix.clone());
        input.rows = labels.into_iter().map(String::from).collect();
        assert!(input.run().is_err());
    }
}

// Two independent random pairings with fixed, balanced margins. Each period
// has 2k records. The top-left count has a hypergeometric distribution.
#[test]
fn same_ten_point_limit_implies_very_different_null_attention() {
    for (k, target) in [(50usize, 0.204128011969), (500, 0.000009434443)] {
        // Relative weights choose(k, x)^2. Start at the mode to avoid overflow.
        let mut weights = vec![0.; k + 1];
        weights[k / 2] = 1.;
        for i in k / 2..k {
            let next = weights[i] * ((k - i) as f64 / (i + 1) as f64).powi(2);
            weights[i + 1] = next;
            weights[k - i - 1] = next;
        }
        let sum = weights.iter().sum::<f64>();
        let mut prob = 0.;
        for (x, px) in weights.iter().enumerate() {
            for (y, py) in weights.iter().enumerate() {
                // Both fitted tables equal the mean. The smaller expected
                // cell is min(x+y,2k-x-y)/2, required to be at least five.
                if (10..=2 * k - 10).contains(&(x + y)) && 10 * x.abs_diff(y) >= k {
                    prob += px * py / (sum * sum);
                }
            }
        }
        assert!((prob - target).abs() < 1e-12);
    }
}
