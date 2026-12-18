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
