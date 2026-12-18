use serde_json::{Value, json};
use sketchy::operations::invoke;

fn input() -> Value {
    serde_json::from_str(include_str!("../examples/shape.json")).unwrap()
}

#[test]
fn blind_spot_is_visible_and_recount_recovers_it() {
    let out = invoke("shape_check", input()).unwrap();
    assert_eq!(out["original"]["status"], "unresolved");
    assert_eq!(out["original"]["inspect"], json!([400.0, 500.0]));
    assert_eq!(out["original"]["evidence"]["shape"], 0.0);
    assert_eq!(out["refined"]["status"], "at_or_above");
    let gap = out["refined"]["evidence"]["shape"].as_f64().unwrap();
    assert!((gap - 0.07).abs() < 1e-12);
}

#[test]
fn disproves_large_shift_and_respects_support() {
    let mut args = input();
    args["threshold"] = json!(0.10);
    args["refined"] = Value::Null;
    assert_eq!(
        invoke("shape_check", args.clone()).unwrap()["original"]["status"],
        "below"
    );
    args["min_rows"] = json!(10001);
    assert_eq!(
        invoke("shape_check", args).unwrap()["original"]["status"],
        "insufficient"
    );
}

#[test]
fn reject_changed_scope_bins_and_lost_cuts() {
    for (key, value) in [
        ("tick", json!(7)),
        ("nulls", json!(1)),
        ("complete", json!(false)),
    ] {
        let mut args = input();
        args["refined"]["current"][key] = value;
        assert!(invoke("shape_check", args).is_err());
    }
    let mut args = input();
    args["refined"]["current"]["bins"][0] = json!(92);
    args["refined"]["current"]["bins"][1] = json!(94);
    assert!(invoke("shape_check", args).is_err());
    let mut args = input();
    for side in ["reference", "current"] {
        args["refined"][side]["layout"]["cuts"][0] = json!(101);
    }
    assert!(invoke("shape_check", args).is_err());
}
