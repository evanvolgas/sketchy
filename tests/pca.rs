use serde_json::{Value, json};
use sketchy::operations::invoke;

fn pair(tick: usize, x: f64, y: f64) -> Value {
    json!({"tick":tick,"values":{"orders":x,"revenue":y}})
}

fn line(n: usize) -> Value {
    let history: Vec<_> = (0..n)
        .map(|i| {
            let x = if i % 2 == 0 { 1. } else { -1. };
            pair(i, x, 7. + 3. * x)
        })
        .collect();
    json!({"series":"sales","history":history})
}

fn score(fit: &Value, windows: Vec<Value>) -> Value {
    let request = json!({"series":"sales","model":fit["model"],"windows":windows});
    invoke("pca_score", request).unwrap()
}

fn close(v: &Value, x: f64) {
    assert!(
        (v.as_f64().unwrap() - x).abs() < 1e-9 * (1. + x.abs()),
        "{v} != {x}"
    );
}

#[test]
fn distinguishes_an_unusual_level_from_a_broken_relationship() {
    let f = invoke("pca_fit", line(80)).unwrap();
    assert_eq!(f["rank"], 1);
    assert_eq!(f["selection"], "auto_variance");
    assert_eq!(f["components"], 1);
    assert_eq!(f["holdout"]["flagged"], 0);
    let rows = vec![pair(80, 1., 10.), pair(81, 1., 4.), pair(90, 10., 37.)];
    let d = &score(&f, rows.clone())["decisions"];
    let variance_ratio = 39. / 40.;
    close(&d[0]["t_squared"], variance_ratio);
    close(&d[0]["p_value"], 1.);
    assert_eq!(d[0]["flagged"], false);
    // Neither marginal is new, but this combination breaks the exact relation.
    close(&d[1]["spe"], 2. * variance_ratio);
    close(&d[1]["t_squared"], 0.);
    close(&d[1]["p_value"], 1. / 21.);
    close(&d[2]["spe"], 0.);
    close(&d[2]["t_squared"], 100. * variance_ratio);
    for i in 1..3 {
        assert_eq!(d[i]["status"], "review");
        assert_eq!(score(&f, vec![rows[i].clone()])["decisions"][0], d[i]);
        for metric in ["t_squared", "spe", "minor_t_squared"] {
            let sum = d[i]["contributions"]
                .as_object()
                .unwrap()
                .values()
                .map(|v| v[metric].as_f64().unwrap())
                .sum();
            close(&d[i][metric], sum);
        }
    }
}

#[test]
fn holdout_cannot_relax_the_frozen_model_or_cutoff() {
    let mut req = line(161);
    let before = invoke("pca_fit", req.clone()).unwrap();
    for i in 120..161 {
        req["history"][i] = pair(i, 1., 4.);
    }
    let after = invoke("pca_fit", req.clone()).unwrap();
    assert_eq!(before["model"], after["model"]);
    assert_eq!(after["holdout"]["flagged"], 41);
    for i in 80..120 {
        req["history"][i] = pair(i, 1., 4.);
    }
    let contaminated = invoke("pca_fit", req).unwrap();
    for field in ["axes", "means", "scales", "normalizers"] {
        assert_eq!(
            before["model"]["state"][field],
            contaminated["model"]["state"][field]
        );
    }
    assert_ne!(before["threshold"], contaminated["threshold"]);
    assert_eq!(contaminated["holdout"]["flagged"], 0);
}

#[test]
fn rank_cutoff_handles_decimal_boundaries_and_conservative_ties() {
    let mut req = line(396);
    req["alpha"] = json!(0.29);
    for i in 0..99 {
        let x = (i + 1) as f64;
        req["history"][198 + i] = pair(198 + i, x, 7. + 3. * x);
    }
    let f = invoke("pca_fit", req).unwrap();
    let d = &score(&f, vec![pair(396, 71., 220.), pair(397, 72., 223.)])["decisions"];
    assert_eq!(d[0]["score"], f["model"]["state"]["calibration_scores"][70]);
    let cutoff = d[0]["score"].as_f64().unwrap();
    let margin = f["relative_tie_margin"].as_f64().unwrap();
    assert_eq!(f["threshold"], cutoff * (1. + margin));
    assert_eq!(d[0]["flagged"], false);
    close(&d[0]["p_value"], 0.30);
    assert_eq!(d[1]["flagged"], true);
    close(&d[1]["p_value"], 0.29);
}

#[test]
fn floating_point_noise_cannot_turn_a_tie_into_a_review() {
    let f = invoke("pca_fit", line(80)).unwrap();
    let along = |i, x| pair(i, x, 7. + 3. * x);
    let r = score(&f, vec![along(80, 1. + 1e-14), along(81, 1. + 1e-8)]);
    let d = &r["decisions"];
    let x = d[0]["score"].as_f64().unwrap();
    assert!(
        x > f["model"]["state"]["calibration_scores"][19]
            .as_f64()
            .unwrap()
    );
    assert!(x < r["threshold"].as_f64().unwrap());
    assert_eq!(d[0]["p_value"], 1.);
    assert_eq!(d[1]["flagged"], true);
}

#[test]
fn exact_ninety_percent_coverage_has_stable_selection() {
    // Correlation 0.8 gives eigenvalues 1.8 and 0.2 at either sample size.
    for n in [80, 160] {
        let history: Vec<_> = (0..n)
            .map(|i| {
                let x = sign(i, 1);
                pair(i, x, if i % 20 < 2 { -x } else { x })
            })
            .collect();
        let f = invoke("pca_fit", json!({"series":"sales","history":history})).unwrap();
        assert_eq!(f["selection"], "auto_variance");
        assert_eq!(f["components"], 1);
        close(&f["explained_variance_ratio"], 0.9);
    }
}

#[test]
fn insufficient_data_never_issues_a_model() {
    let blocked = |r, reason: &str| {
        let f = invoke("pca_fit", r).unwrap();
        assert_eq!(f["status"], "insufficient");
        assert!(f["model"].is_null());
        assert!(f["blockers"].as_array().unwrap().contains(&json!(reason)));
    };
    blocked(line(79), "insufficient_history");
    let mut r = line(80);
    r["alpha"] = json!(0.01);
    blocked(r, "insufficient_calibration_resolution");
    let mut r = line(80);
    r["components"] = json!(2);
    blocked(r, "components_exceed_rank");
    let mut r = line(80);
    for i in 0..40 {
        r["history"][i]["values"]["orders"] = json!(4);
    }
    blocked(r, "constant_features");
    let mut r = line(80);
    for i in 0..80 {
        r["history"][i]["values"]["orders"] = json!(u8::from(i % 4 < 2));
    }
    let auto = invoke("pca_fit", r.clone()).unwrap();
    assert_eq!(auto["components"], 2);
    r["components"] = json!(1);
    blocked(r, "components_split_tie");
}

#[test]
fn rejects_stale_ticks_partial_data_and_changed_models() {
    let f = invoke("pca_fit", line(80)).unwrap();
    let req = json!({"series":"sales","model":f["model"],"windows":[pair(80,1.,10.)]});
    for (path, value) in [
        ("/series", json!("other")),
        ("/windows/0/tick", json!(79)),
        ("/model/state/axes/0/loadings/0", json!(0.)),
        ("/model/state/calibration_scores", json!([])),
        ("/model/state/version", json!(2)),
        ("/model/state/components", json!(0)),
        ("/model/state/selection", json!("auto_full_rank")),
        ("/model/state/scales/0", json!(0.)),
        ("/model/state/means/0", json!(1.)),
        ("/model/state/alpha", json!(0.2)),
        ("/model/digest", json!("bad")),
    ] {
        let mut changed = req.clone();
        *changed.pointer_mut(path).unwrap() = value;
        assert!(invoke("pca_score", changed).is_err(), "{path}");
    }
    for bad in [
        json!({"tick":81,"values":{"orders":1}}),
        json!({"tick":81,"values":{"orders":1,"revenue":10,"extra":0}}),
        json!({"tick":81,"values":{"orders":1,"revenue":10},"complete":false}),
        pair(80, 1., 10.),
        pair(81, f64::MAX, 2.),
    ] {
        let mut changed = req.clone();
        changed["windows"].as_array_mut().unwrap().push(bad);
        assert!(invoke("pca_score", changed).is_err());
    }
}

fn sign(tick: usize, mask: usize) -> f64 {
    if (tick & mask).count_ones().is_multiple_of(2) {
        1.
    } else {
        -1.
    }
}

#[test]
fn monitors_one_quiet_direction_among_noisier_residuals() {
    // One shared level, one moderate perturbation, one nearly exact equality.
    let history: Vec<_> = (0..128)
        .map(|i| {
            let x = sign(i, 1);
            json!({"tick":i,"values":{"a":x,"b":x+0.01*sign(i,2),"c":x+0.5*sign(i,4)}})
        })
        .collect();
    let f = invoke("pca_fit", json!({"series":"sales","history":history})).unwrap();
    assert_eq!(f["components"], 1);
    let r = json!({"tick":128,"values":{"a":0.,"b":0.05,"c":0.}});
    let d = &score(&f, vec![r])["decisions"][0];
    assert_eq!(d["flagged"], true);
    let normalizers = &f["model"]["state"]["normalizers"];
    let scaled = |key: &str| d[key].as_f64().unwrap() / normalizers[key].as_f64().unwrap();
    let threshold = f["threshold"].as_f64().unwrap();
    assert!(scaled("t_squared") < threshold && scaled("spe") < threshold);
    close(&d["score"], scaled("minor_t_squared"));
}

#[test]
fn resolves_small_variances_just_above_the_numerical_floor() {
    // Two orthogonal signs, with one entering the second column at tiny scale.
    let noise = 3e-4;
    let history: Vec<_> = (0..128)
        .map(|i| {
            let x = sign(i, 1);
            pair(i, x, x + noise * sign(i, 2))
        })
        .collect();
    let req = json!({"series":"sales","history":history,"components":2});
    let f = invoke("pca_fit", req).unwrap();
    let d = &score(&f, vec![pair(128, 0., 0.001)])["decisions"][0];
    close(&d["t_squared"], 63. / 64. * (0.001_f64 / noise).powi(2));
}

fn orthogonal() -> Value {
    // Eight orthogonal columns, no principal direction to favor.
    let history: Vec<_> = (0..128)
        .map(|i| {
            let values = (1..=8)
                .map(|j| (j.to_string(), json!(sign(i, j))))
                .collect::<serde_json::Map<_, _>>();
            json!({"tick":i,"values":values})
        })
        .collect();
    json!({"series":"sales","history":history})
}

#[test]
fn automatic_high_rank_fit_checks_individual_features_jointly() {
    let mut req = orthogonal();
    let f = invoke("pca_fit", req.clone()).unwrap();
    assert_eq!(f["components"], 8);
    assert_eq!(f["selection"], "auto_full_rank");
    assert_eq!(f["components_for_90_percent"], 8);
    close(&f["attainable_alpha"], 1. / 33.);
    let r = json!({"tick":128,"values":{"1":2,"2":0,"3":0,"4":0,"5":0,"6":0,"7":0,"8":0}});
    let d = &score(&f, vec![r.clone()])["decisions"][0];
    close(&d["t_squared"], 4. * 63. / 64.);
    close(&d["score"], 4. * 63. / 64.);
    assert_eq!(d["dominant"], "max_z_squared");
    assert_eq!(d["score"], d["max_z_squared"]);
    assert_eq!(d["flagged"], true);
    req["components"] = json!(8);
    let explicit = invoke("pca_fit", req).unwrap();
    assert_eq!(explicit["selection"], "explicit");
    let d = &score(&explicit, vec![r])["decisions"][0];
    close(&d["score"], 0.5);
    assert!(d.get("max_z_squared").is_none());
    assert_eq!(d["flagged"], false);
}

#[test]
fn high_rank_keeps_a_single_exact_relationship_among_independent_columns() {
    let mut req = orthogonal();
    for row in req["history"].as_array_mut().unwrap() {
        row["values"]["2"] = row["values"]["1"].clone();
    }
    let mut broken = req["history"][0].clone();
    broken["tick"] = json!(128);
    broken["values"]["2"] = json!(-1.);
    let f = invoke("pca_fit", req).unwrap();
    assert_eq!(f["selection"], "auto_full_rank");
    assert_eq!(f["rank"], 7);
    let d = &score(&f, vec![broken])["decisions"][0];
    close(&d["max_z_squared"], 63. / 64.);
    close(&d["spe"], 2. * 63. / 64.);
    assert_eq!(d["flagged"], true);
}

#[test]
fn two_part_center_keeps_a_half_unit_on_large_offsets() {
    let history: Vec<_> = (0..128)
        .map(|i| {
            pair(
                i,
                9e15 + f64::from(u8::from(i % 2 == 0)),
                1e-150 * sign(i, 2),
            )
        })
        .collect();
    let f = invoke("pca_fit", json!({"series":"sales","history":history})).unwrap();
    let d = &score(&f, vec![pair(128, 9e15, 1e-150)])["decisions"][0];
    close(&d["t_squared"], 2. * 63. / 64.);
    close(&d["p_value"], 1.);
}

fn with_contexts() -> Value {
    let mut req = line(80);
    let mut full = Vec::new();
    for (i, row) in req["history"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        row["tick"] = json!(2 * i);
        row["context"] = json!("n=256");
        full.push(row.take());
        let mut other = pair(2 * i + 1, 999., -999.);
        other["context"] = json!("n=4096");
        full.push(other);
    }
    json!({"series":"sales","history":full,"context":"n=256"})
}

#[test]
fn context_filters_before_splitting_and_binds_future_windows() {
    let f = invoke("pca_fit", with_contexts()).unwrap();
    let unbound = invoke("pca_fit", line(80)).unwrap();
    assert_eq!(f["context"], "n=256");
    assert_eq!(f["through_tick"], 159);
    assert_eq!(f["total_ticks"], 160);
    assert_eq!(f["selected_ticks"], 80);
    for key in [
        "training_ticks",
        "calibration_ticks",
        "holdout",
        "threshold",
    ] {
        assert_eq!(f[key], unbound[key]);
    }
    let mut expected = unbound["model"]["state"].clone();
    assert!(expected.get("context").is_none() && expected.get("total_ticks").is_none());
    expected["through_tick"] = json!(159);
    expected["context"] = json!("n=256");
    expected["total_ticks"] = json!(160);
    assert_eq!(f["model"]["state"], expected);
    let mut r = pair(162, 1., 4.);
    r["context"] = json!("n=256");
    let result = score(&f, vec![r.clone()]);
    assert_eq!(result["context"], "n=256");
    assert_eq!(result["decisions"][0]["flagged"], true);
    let req = json!({"series":"sales","model":f["model"],"windows":[r]});
    for (path, value) in [
        ("/windows/0/context", Value::Null),
        ("/windows/0/context", json!("n=4096")),
        ("/windows/0/tick", json!(159)),
        ("/model", unbound["model"].clone()),
    ] {
        let mut changed = req.clone();
        *changed.pointer_mut(path).unwrap() = value;
        assert!(invoke("pca_score", changed).is_err(), "{path}");
    }
    let mut relabeled = req;
    relabeled["windows"][0]["context"] = json!("n=4096");
    relabeled["model"]["state"]["context"] = json!("n=4096");
    assert!(
        invoke("pca_score", relabeled)
            .unwrap_err()
            .to_string()
            .contains("model changed")
    );
}

#[test]
fn excluded_contexts_still_require_valid_history_and_never_count_as_support() {
    let mut incomplete = with_contexts();
    incomplete["history"][1]["complete"] = json!(false);
    assert!(invoke("pca_fit", incomplete).is_err());
    for (path, value) in [
        ("/context", Value::Null),
        ("/context", json!("n=256 ")),
        ("/history/1/context", json!(" ")),
        ("/history/1/context", json!("n=\t4096")),
        ("/history/1/context", Value::Null),
        ("/history/1/tick", json!(5)),
        ("/history/1/values", json!({"other":1})),
    ] {
        let mut req = with_contexts();
        *req.pointer_mut(path).unwrap() = value;
        assert!(invoke("pca_fit", req).is_err(), "{path}");
    }
    for (context, count) in [("n=256", 79), ("unseen", 0)] {
        let mut req = with_contexts();
        req["context"] = json!(context);
        req["history"][0]["context"] = json!("n=4096");
        let f = invoke("pca_fit", req).unwrap();
        assert_eq!(f["status"], "insufficient");
        assert_eq!(f["selected_ticks"], count);
        assert_eq!(f["through_tick"], 159);
        assert!(f["model"].is_null());
    }
}

#[test]
fn compact_keeps_first_flags_and_global_peak_without_joining_across_gaps() {
    let f = invoke("pca_fit", line(80)).unwrap();
    let bad = |t| pair(t, 1., 4.);
    let mut rows = vec![
        pair(80, 1., -100.),
        bad(81),
        bad(83),
        pair(84, 1., 10.),
        bad(85),
    ];
    let compact = |rows: &[Value]| {
        invoke(
            "pca_score",
            json!({"series":"sales","model":f["model"],"windows":rows,"compact":true}),
        )
        .unwrap()
    };
    let first = compact(&rows);
    assert!(first.get("decisions").is_none());
    let r = &first["review"];
    assert_eq!(r["runs"], 3);
    assert_eq!(r["flagged"], 4);
    assert_eq!(r["unscored_between"], 1);
    assert_eq!(r["recent"][0]["first"], 80);
    assert_eq!(r["recent"][0]["last"], 81);
    assert_eq!(r["recent"][1]["first"], 83);
    assert_eq!(r["recent"][1]["last"], 83);
    for t in 86..2000 {
        rows.push(if t % 2 == 0 { pair(t, 1., 10.) } else { bad(t) });
    }
    let summary = compact(&rows);
    let r = &summary["review"];
    assert_eq!(r["recent"].as_array().unwrap().len(), 5);
    assert_eq!(r["recent"][4]["last"], 1999);
    assert_eq!(r["omitted_runs"], 955);
    assert_eq!(r["peak"]["tick"], 80);
    let flags = r["flags_in_input_order"].as_str().unwrap();
    assert_eq!(flags.len(), rows.len());
    assert!(flags.starts_with("11101"));
    assert_eq!(flags.matches('1').count(), 961);
    assert!(summary.to_string().len() < 4096);
    let quiet = compact(&[pair(80, 1., 10.)]);
    assert_eq!(quiet["review"]["runs"], 0);
    assert!(quiet["review"]["peak"].is_null());
}
