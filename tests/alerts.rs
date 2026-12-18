use serde_json::{Value, json};
use sketchy::operations::invoke;

fn example() -> Value {
    serde_json::from_str(include_str!("../examples/alerts.json")).unwrap()
}

#[test]
fn suppress_retries_escalate_and_resolve_once() {
    let out = invoke("alert_preview", example()).unwrap();
    assert_eq!(out["dry_run"], true);
    assert_eq!(out["observation_mode"], "caller_managed");
    assert_eq!(out["events"].as_array().unwrap().len(), 3);
    for (i, (t, route)) in [(2, "owner"), (4, "page"), (6, "resolve")]
        .iter()
        .enumerate()
    {
        let event = &out["events"][i];
        assert_eq!(&event["tick"], t);
        assert_eq!(&event["route"], route);
        assert_eq!(event["episode_start"], 2);
    }
    assert_eq!(out["last_good_tick"], 6);
    assert!(out["active_since"].is_null());
}

#[test]
fn immediate_page_and_no_clear_on_unknown_impact() {
    let mut input = example();
    input["observations"][0]["impact_confirmed"] = json!(true);
    input["observations"][5]["impact_confirmed"] = Value::Null;
    let out = invoke("alert_preview", input).unwrap();
    assert_eq!(out["events"].as_array().unwrap().len(), 1);
    assert_eq!(out["events"][0]["route"], "page");
    assert_eq!(out["active_since"], 1);
    assert_eq!(out["last_good_tick"], 0);
    assert_eq!(out["paged"], true);
}

#[test]
fn warnings_for_missing_heartbeats_or_monitor_incidents() {
    let mut input = example();
    input["observations"][1]["verdict"] = Value::Null;
    input["observations"][2]["verdict"] = Value::Null;
    assert_eq!(
        invoke("alert_preview", input.clone()).unwrap()["events"][0]["tick"],
        3
    );
    input["observations"][0]["incident"] = json!(true);
    assert_eq!(
        invoke("alert_preview", input).unwrap()["events"][0]["tick"],
        1
    );
}

#[test]
fn reject_missing_ticks_and_unverified_publication() {
    for (key, value) in [("tick", json!(2)), ("published", json!(true))] {
        let mut input = example();
        input["observations"][0][key] = value;
        assert!(invoke("alert_preview", input).is_err());
    }
}

#[test]
fn provisional_health_at_the_deadline_never_triggers_a_page() {
    let mut input = example();
    input["recovery_ticks"] = json!(2);
    input["observations"][3] = input["observations"][5].clone();
    input["observations"][3]["tick"] = json!(4);
    input["observations"].as_array_mut().unwrap().truncate(4);
    let result = invoke("alert_preview", input.clone()).unwrap();
    assert_eq!(result["events"].as_array().unwrap().len(), 1);
    assert_eq!(result["active_since"], 2);
    assert_eq!(result["recovery_progress"], 1);
    input["recovery_ticks"] = json!(0);
    assert!(invoke("alert_preview", input).is_err());
}
