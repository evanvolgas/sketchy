use serde_json::{Value, json};
use sketchy::{
    embedding::{fit_jsonl, profile_jsonl},
    operations::invoke,
};
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};

fn space() -> Value {
    json!({"model":"encoder@3","preprocessing":"pool:v2","dimensions":2})
}

fn fit(rows: Value) -> Value {
    invoke("embedding_fit", json!({"space":space(),"vectors":rows})).unwrap()
}

fn profile(fit: &Value, rows: Value, id: Option<&str>) -> Value {
    invoke(
        "embedding_profile",
        json!({"space":space(),"layout":fit["layout"],"vectors":rows,"shard_id":id}),
    )
    .unwrap()
}

fn compare(fit: &Value, current: Value) -> Value {
    invoke(
        "embedding_compare",
        json!({"layout":fit["layout"],"reference":fit["reference"],"current":current}),
    )
    .unwrap()
}

#[test]
fn opposite_associations_separate_despite_identical_norms_margins_and_centroids() {
    let fitted = fit(json!([[1, 1], [-1, -1]]));
    assert_eq!(
        fitted["layout"]["id"],
        "6565755d37e1078eab5eeb52aefcb7e958a6848f56d4b075248d6b16325827b0"
    );
    assert_eq!(fit(json!([[-1, -1], [1, 1]])), fitted);
    let rows = json!([[1, -1], [-1, 1]]);
    let changed = compare(&fitted, profile(&fitted, rows, None));
    assert_eq!(changed["advisory_only"], true);
    assert_eq!(changed["centroid_l2"], 0.);
    assert_eq!(changed["concentration_delta"], 0.);
    assert_eq!(changed["norm_ks"], 0.);
    assert_eq!(changed["projection_max_ks"], 0.5);
    assert!(changed["projection_mean_ks"].as_f64().unwrap() > 0.4);
    let same = compare(&fitted, fitted["reference"].clone());
    assert_eq!(same["projection_mean_ks"], 0.);
    assert_eq!(same["projection_max_ks"], 0.);
    assert!(same.get("vectors").is_none() && fitted.get("vectors").is_none());
}

#[test]
fn distinguishes_magnitude_direction_collapse_and_missing_direction_support() {
    let fitted = fit(json!([[1, 0], [-1, 0]]));
    for scale in [0.5, 2., 1e-200, 1e200] {
        let scaled = compare(
            &fitted,
            profile(&fitted, json!([[scale, 0], [-scale, 0]]), None),
        );
        assert_eq!(scaled["norm_ks"], 1.);
        assert_eq!(scaled["projection_max_ks"], 0.);
        assert_eq!(scaled["centroid_l2"], 0.);
    }
    let collapsed = compare(
        &fitted,
        profile(&fitted, json!([[1, 0], [1, 0], [0, 0], [-0.0, 0]]), None),
    );
    assert_eq!(collapsed["concentration_delta"], 1.);
    assert_eq!(collapsed["centroid_l2"], 1.);
    assert_eq!(collapsed["zero_rate_delta"], 0.5);
    assert_eq!(collapsed["norm_ks"], 0.5);
    let zero = compare(&fitted, profile(&fitted, json!([[0, 0]]), None));
    assert_eq!(zero["zero_rate_delta"], 1.);
    assert_eq!(
        zero["direction_support"],
        json!({
            "reference_nonzero":2, "current_nonzero":0, "reference_all_zero":false,
            "current_all_zero":true, "directions_comparable":false, "bin_collision_comparable":false
        })
    );
    for field in [
        "centroid_l2",
        "current_concentration",
        "concentration_delta",
        "projection_mean_ks",
        "projection_max_ks",
        "peak_projection",
    ] {
        assert_eq!(zero.get(field), Some(&Value::Null));
    }
    let tiny = f64::from_bits(1);
    let extreme = profile(&fitted, json!([[tiny, 0], [0, f64::MAX]]), None);
    assert_eq!(extreme["zero_vectors"], 0);
    assert_eq!(extreme["unit_sum_q30"], json!(["1073741824", "1073741824"]));
}

#[test]
fn merging_named_disjoint_shards_is_associative_and_matches_a_single_pass() {
    let fitted = fit(json!([[3, 4], [-5, 9], [1.2, 4.6]]));
    let a = profile(&fitted, json!([[3, 4], [1.2, 4.6]]), Some("a"));
    let b = profile(&fitted, json!([[-5, 9]]), Some("b"));
    let c = profile(&fitted, json!([[0, 0]]), Some("c"));
    let args = |shards: Value| json!({"layout":fitted["layout"],"space":space(),"disjoint":true,"shards":shards});
    let merge = |shards| invoke("embedding_profile", args(shards));
    let ac = merge(json!([a, c])).unwrap();
    let merged = merge(json!([b, ac])).unwrap();
    assert_eq!(merged, merge(json!([c, a, b])).unwrap());
    let mut whole = profile(&fitted, json!([[1.2, 4.6], [0, 0], [-5, 9], [3, 4]]), None);
    assert!(merge(json!([whole, b])).is_err());
    whole["shard_ids"] = json!(["a", "b", "c"]);
    assert_eq!(merged, whole);
    assert!(merge(json!([a, ac])).is_err());
    let mut request = args(json!([a, b]));
    request["disjoint"] = false.into();
    assert!(invoke("embedding_profile", request).is_err());
}

#[test]
fn rejects_incompatible_or_corrupted_summaries_and_layouts() {
    let fitted = fit(json!([[1, 0], [-1, 0]]));
    let summary = &fitted["reference"];
    for (field, value) in [
        ("model", json!("encoder@4")),
        ("preprocessing", json!("pool:v1")),
        ("dimensions", json!(3)),
    ] {
        let mut wrong = space();
        wrong[field] = value;
        let request = json!({"space":wrong,"layout":fitted["layout"],"vectors":[[1,0]]});
        assert!(invoke("embedding_profile", request).is_err());
    }
    for path in [
        "/layout/seed",
        "/layout/sample_bounds/0/0",
        "/current/outside/0/0",
        "/current/outside/1/1",
        "/layout/projection_cuts/0/0",
        "/current/zero_vectors",
        "/current/rows",
        "/current/norm_bins/0",
        "/current/projection_bins/1/0",
    ] {
        let mut req = json!({"layout":fitted["layout"],"reference":summary,"current":summary});
        let value = if path.starts_with("/layout/") {
            42
        } else {
            u64::MAX
        };
        *req.pointer_mut(path).unwrap() = json!(value);
        assert!(invoke("embedding_compare", req).is_err(), "{path}");
    }
    let mut req = json!({"layout":fitted["layout"],"reference":summary,"current":summary});
    req["current"]["unit_sum_q30"][0] = json!(i128::MIN.to_string());
    assert!(invoke("embedding_compare", req).is_err());
    let other = fit(json!([[0, 2], [0, 1]]));
    let req = json!({"layout":fitted["layout"],"reference":summary,"current":other["reference"]});
    assert!(invoke("embedding_compare", req).is_err());
}

#[test]
fn rejects_empty_training_zero_only_training_and_invalid_vectors() {
    for rows in [
        json!([]),
        json!([[0, 0]]),
        json!([[1]]),
        json!([[f64::MAX, f64::MAX]]),
        json!([[null, 2]]),
    ] {
        assert!(invoke("embedding_fit", json!({"space":space(),"vectors":rows})).is_err());
    }
    for (field, value) in [
        ("seed", -1),
        ("projections", 0),
        ("projections", 129),
        ("bins", 3),
        ("bins", 65),
    ] {
        let mut request = json!({"space":space(),"vectors":[[1,2]]});
        request[field] = json!(value);
        assert!(invoke("embedding_fit", request).is_err());
    }
}

#[test]
fn streamed_and_inline_profiles_match_and_bad_lines_are_not_echoed() {
    let rows = b"[1,0]\r\n[0,0]\n[0,2]";
    let fitted = fit(json!([[1, 0], [0, 0], [0, 2]]));
    let mut bad = json!({"space":space(),"vectors":[["sensitive",2]]});
    for op in ["embedding_fit", "embedding_profile"] {
        let error = invoke(op, bad.clone()).unwrap_err();
        assert!(!format!("{error:#}").contains("sensitive"));
        bad["layout"] = fitted["layout"].clone();
    }
    let input = BufReader::with_capacity(3, Cursor::new(rows));
    assert_eq!(fit_jsonl(input, json!({"space":space()})).unwrap(), fitted);
    let options = json!({"layout":fitted["layout"],"space":space()});
    assert_eq!(
        profile_jsonl(&rows[..], options.clone()).unwrap(),
        fitted["reference"]
    );
    for bad in [
        "",
        "[1,2]\n\n",
        "[1,2]\n[1]",
        "[\"sensitive\",1]",
        "[1e999,1]",
    ] {
        let error = profile_jsonl(bad.as_bytes(), options.clone()).unwrap_err();
        assert!(!format!("{error:#}").contains("sensitive"));
    }
    let huge = " ".repeat(256 * 1024) + "[1,2]";
    assert!(profile_jsonl(huge.as_bytes(), options).is_err());
    assert!(fit_jsonl(Cursor::new(rows), json!({"space":space(),"vectors":[]})).is_err());
}

#[test]
fn streamed_fit_counts_every_row_with_bounded_cut_sample() {
    let file = "[1,0]\n[0,1]\n".repeat(17000);
    let options = json!({"space":space(),"seed":23,"projections":2});
    let run = || fit_jsonl(Cursor::new(&file), options.clone()).unwrap();
    let fitted = run();
    assert_eq!(fitted, run());
    assert_eq!(fitted["cut_sample_rows"], 32768);
    assert_eq!(fitted["reference"]["rows"], 34000);
    let options = json!({"space":space(),"layout":fitted["layout"]});
    assert_eq!(
        profile_jsonl(file.as_bytes(), options).unwrap(),
        fitted["reference"]
    );
}

#[test]
fn refuses_to_count_a_different_file_after_sampling() {
    struct Changing(Cursor<Vec<u8>>);
    impl Read for Changing {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(buf)
        }
    }
    impl Seek for Changing {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            if matches!(pos, SeekFrom::Start(0)) {
                self.0.get_mut()[1] = b'2';
            }
            self.0.seek(pos)
        }
    }
    let file = BufReader::new(Changing(Cursor::new(b"[1,0]\n".to_vec())));
    let error = fit_jsonl(file, json!({"space":space()})).unwrap_err();
    assert!(error.to_string().contains("changed during fit"));
}

#[test]
fn collisions_find_antipodal_collapse_and_context_binds_reference_and_row_count() {
    let fitted = fit(json!([[1, 0], [-1, 0], [0, 1], [0, -1]]));
    let same = compare(&fitted, fitted["reference"].clone());
    let rows = profile(&fitted, json!([[1, 0], [1, 0], [-1, 0], [-1, 0]]), None);
    let collapsed = compare(&fitted, rows.clone());
    assert_eq!(collapsed["centroid_l2"], 0.);
    assert_eq!(collapsed["concentration_delta"], 0.);
    assert!(
        collapsed["projection_bin_collision_delta"]
            .as_f64()
            .unwrap()
            > 0.25
    );
    assert_eq!(
        collapsed["scores"]["abs_projection_collision_delta"],
        collapsed["projection_bin_collision_delta"]
    );
    assert_eq!(collapsed["context"], same["context"]);
    let tiny = compare(&fitted, profile(&fitted, json!([[1, 0]]), None));
    assert_ne!(tiny["context"], same["context"]);
    assert_eq!(tiny["direction_support"]["directions_comparable"], true);
    assert_eq!(tiny["direction_support"]["bin_collision_comparable"], false);
    assert_eq!(
        tiny["scores"].get("abs_projection_collision_delta"),
        Some(&Value::Null)
    );
    let other = json!({"layout":fitted["layout"],"reference":rows});
    let reverse = compare(&other, fitted["reference"].clone());
    assert_ne!(reverse["context"], same["context"]);
    assert_eq!(reverse["scores"], collapsed["scores"]);
}

#[test]
fn max_count_centroid_roundtrip_and_merge_overflow() {
    let tiny = f64::from_bits(1);
    let fitted = fit(json!([[tiny, 0]]));
    let doubled = profile(&fitted, json!([[2. * tiny, 0]]), None);
    assert_eq!(compare(&fitted, doubled)["norm_ks"], 1.);
    let mut huge = profile(&fitted, json!([[tiny, 0]]), Some("large"));
    let n = 1_u64 << 53;
    huge["rows"] = json!(n);
    huge["unit_sum_q30"][0] = json!((i128::from(n) << 30).to_string());
    for b in huge["norm_bins"].as_array_mut().unwrap() {
        if *b == 1 {
            *b = json!(n);
        }
    }
    for bins in huge["projection_bins"].as_array_mut().unwrap() {
        for b in bins.as_array_mut().unwrap() {
            if *b == 1 {
                *b = json!(n);
            }
        }
    }
    let scores = compare(&fitted, huge.clone());
    assert_eq!(scores["current_projection_bin_collision"], 1.);
    assert_eq!(scores["centroid_l2"], 0.);
    let extra = profile(&fitted, json!([[tiny, 0]]), Some("extra"));
    let args =
        json!({"space":space(),"layout":fitted["layout"],"shards":[huge,extra],"disjoint":true});
    assert!(invoke("embedding_profile", args).is_err());
}

#[test]
fn extrema_detect_changes_inside_both_outer_bins_and_merge_without_losing_resolution() {
    // The first seeded projection increases over this arc. Both end points
    // move beyond the sample range while remaining in the same outer bins.
    for bins in [4, 16, 64] {
        let mut rows: Vec<_> = (0..128).map(|y| [1024., y as f64]).collect();
        let fitted = invoke(
            "embedding_fit",
            json!({"space":space(),"vectors":rows,"projections":1,"bins":bins}),
        )
        .unwrap();
        rows[0] = [512., -1.];
        rows[127] = [1024., 128.];
        let a = profile(&fitted, json!(&rows[..63]), Some("a"));
        let b = profile(&fitted, json!(&rows[63..]), Some("b"));
        let summary = invoke(
            "embedding_profile",
            json!({"space":space(),"layout":fitted["layout"],"shards":[a,b],"disjoint":true}),
        )
        .unwrap();
        assert_eq!(summary["outside"], json!([[1, 1], [1, 1]]));
        for key in ["norm_bins", "projection_bins"] {
            assert_eq!(summary[key], fitted["reference"][key]);
        }
        let scores = compare(&fitted, summary);
        assert_eq!(scores["norm_ks"], 1. / 128.);
        assert_eq!(scores["projection_mean_ks"], 1. / 128.);
        assert_eq!(scores["projection_bin_collision_delta"], 0.);
    }
}
