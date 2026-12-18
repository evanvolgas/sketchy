use serde_json::{Value, json};
use sketchy::operations::invoke;

fn run(v: &Value) -> Value {
    invoke("quiet_audit", v.clone()).unwrap()
}
fn request() -> Value {
    let mut p = json!({"series":"orders","policy_id":"release-410","first_tick":10,
        "outcomes":"01?0".repeat(50),"sample_size":10});
    let plan = run(&p);
    assert_eq!(plan["if_none_found_upper_95"], 24);
    assert_eq!(plan["quiet"], 100);
    assert_eq!(plan["unscored"], 50);
    p["draw"] = json!({"plan_id":plan["plan_id"],"seed":"ab".repeat(32)});
    p
}

#[test]
fn sample_is_reproducible_and_missing_labels_are_never_assumed_clean() {
    let mut p = request();
    let draw = run(&p);
    assert_eq!(run(&p), draw);
    let ticks = draw["ticks"].as_array().unwrap();
    assert_eq!(ticks.len(), 10);
    for t in ticks {
        assert!(matches!((t.as_u64().unwrap() - 10) % 4, 0 | 3));
    }
    p["review"] =
        json!({"sample_id":draw["sample_id"],"harmful":&ticks[..1],"cleared":&ticks[1..9]});
    let partial = run(&p);
    assert_eq!(partial["status"], "incomplete");
    assert_eq!(partial["possible_harmful"], json!([1, 92]));
    assert!(partial.get("upper_95").is_none());
    assert!(partial.get("if_none_found_upper_95").is_none());
    p["review"]["cleared"] = json!(&ticks[1..]);
    let full = run(&p);
    assert_eq!(full["status"], "reviewed");
    assert_eq!(full["upper_95"], 38);
    for (field, value) in [
        ("/first_tick", json!(11)),
        ("/policy_id", json!("changed")),
        ("/outcomes", json!("0".repeat(200))),
        ("/draw/seed", json!("ba".repeat(32))),
        ("/sample_size", json!(11)),
        ("/review/cleared/0", ticks[0].clone()),
        ("/review/cleared/1", json!(11)),
        ("/review/sample_id", json!("other")),
    ] {
        let mut changed = p.clone();
        *changed.pointer_mut(field).unwrap() = value;
        assert!(invoke("quiet_audit", changed).is_err(), "{field}");
    }
}

#[test]
fn census_has_no_sampling_uncertainty_and_boundaries_fail_closed() {
    let mut p = request();
    p["outcomes"] = json!("00?1");
    p["sample_size"] = json!(2);
    p["first_tick"] = json!(u64::MAX - 3);
    p["draw"] = Value::Null;
    let plan = run(&p);
    assert_eq!(plan["if_none_found_upper_95"], 0);
    p["draw"] = json!({"plan_id":plan["plan_id"],"seed":"01".repeat(32)});
    let d = run(&p);
    p["review"] = json!({"sample_id":d["sample_id"],"harmful":d["ticks"],"cleared":[]});
    assert_eq!(run(&p)["upper_95"], 2);
    for (field, value) in [
        ("first_tick", json!(u64::MAX - 2)),
        ("sample_size", json!(0)),
        ("sample_size", json!(3)),
        ("outcomes", json!("00-0")),
        ("outcomes", json!("")),
    ] {
        let mut q = p.clone();
        q["review"] = Value::Null;
        q["draw"] = Value::Null;
        q[field] = value;
        assert!(invoke("quiet_audit", q).is_err());
    }
}

fn expanded(outcomes: &str, quiet: usize, unscored: usize) -> Value {
    let mut req = json!({"series":"payments","policy_id":"p1","first_tick":0,
        "outcomes":outcomes,"sample_size":quiet,"unscored_sample_size":unscored});
    let plan = run(&req);
    req["draw"] = json!({"seed":"cd".repeat(32),"plan_id":plan["plan_id"]});
    req
}

#[test]
fn missing_scores_and_quiet_ticks_use_their_own_sampling_rates() {
    let mut req = expanded(&("0".repeat(100) + &"?".repeat(50) + "1111"), 10, 10);
    let sample = run(&req);
    let mut ticks = sample["ticks"].as_array().unwrap().clone();
    assert!(ticks[9].as_u64().unwrap() < 100 && ticks[10].as_u64().unwrap() >= 100);
    let harmful = [ticks.remove(10), ticks.remove(0)];
    req["review"] = json!({"sample_id":sample["sample_id"],"cleared":ticks,"harmful":harmful,"flagged_labels":"101?"});
    let partial = run(&req);
    assert_eq!(partial["pending_flagged"], 1);
    assert_eq!(partial["status"], "incomplete");
    assert!(partial.get("missed_estimate").is_none());
    req["review"]["flagged_labels"] = json!("1010");
    let complete = run(&req);
    assert_eq!(complete["status"], "reviewed");
    assert_eq!(complete["missed_estimate"], 15.0);
    // Exact one-sided 97.5% hypergeometric bounds for these groups are 42 and 20.
    assert_eq!(complete["missed_upper_95"], 62);
    assert_eq!(complete["recall_lower_95"], 2. / 64.);
    assert_eq!(complete["precision"], 0.5);
    for (path, value) in [
        ("/review/flagged_labels", json!("000")),
        ("/review/flagged_labels", json!("101x")),
        ("/review/harmful/0", json!(150)),
        ("/sample_size", json!(0)),
        ("/unscored_sample_size", json!(9)),
        ("/unscored_sample_size", Value::Null),
    ] {
        let mut wrong = req.clone();
        *wrong.pointer_mut(path).unwrap() = value;
        assert!(invoke("quiet_audit", wrong).is_err(), "{path}");
    }
    req["review"]["cleared"].as_array_mut().unwrap().pop();
    assert!(run(&req).get("recall_lower_95").is_none());
}

#[test]
fn full_census_and_undefined_rates_stay_distinct() {
    for (schedule, q, u, labels, harmful, recall, precision) in [
        ("??", 0, 2, "", vec![], Value::Null, Value::Null),
        ("??1", 0, 2, "1", vec![0], json!(0.5), json!(1.0)),
        ("001", 2, 0, "0", vec![0, 1], json!(0.0), json!(0.0)),
    ] {
        let mut req = expanded(schedule, q, u);
        let sample = run(&req);
        req["review"] = json!({"sample_id":sample["sample_id"], "flagged_labels":labels,
          "harmful":harmful,"cleared":(harmful.len()..2).collect::<Vec<_>>()});
        let result = run(&req);
        assert_eq!(result["missed_upper_95"], harmful.len());
        assert_eq!(result["recall_lower_95"], recall);
        assert_eq!(result["precision"], precision);
    }
}
