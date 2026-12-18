use serde_json::{Value, json};
use sketchy::operations::invoke;

fn sample() -> Value {
    let receipt = invoke("audit", audit()).unwrap();
    json!({"dataset":"orders","scope":"day=2026-12-17","tick":42,
      "visible":{"identity":receipt["identity"], "audit_id":receipt["audit_id"], "generation":9},
      "receipt":receipt, "incident":false,"impact_confirmed":false})
}

fn audit() -> Value {
    serde_json::from_str(include_str!("../examples/wap/audit.json")).unwrap()
}

fn schedule(out: Value) -> Value {
    json!({"owner":"team","dataset":"orders","scope":"day=2026-12-17","page_after_ticks":2,"warn_after_ticks":1,
      "last_good_tick":40,"observations":[{"tick":41,"published":false,"reason":"missing heartbeat"}, out]})
}

fn with_prior(out: Value) -> Value {
    invoke("alert_preview", schedule(out)).unwrap()
}

#[test]
fn resolution_requires_a_matched_publication_and_observed_health() {
    let mut req = sample();
    let obs = invoke("release_observation", req.clone()).unwrap();
    assert_eq!(obs["audit_id"], req["receipt"]["audit_id"]);
    assert_eq!(obs["published"], true);
    assert!(obs.get("fields").is_none());
    assert_eq!(with_prior(obs)["events"][1]["route"], "resolve");
    for label in ["incident", "impact_confirmed", "visible"] {
        let mut incomplete = req.clone();
        incomplete[label] = Value::Null;
        let obs = invoke("release_observation", incomplete).unwrap();
        assert_eq!(with_prior(obs)["events"][1]["route"], "page");
    }
    req["visible"] = Value::Null;
    req["receipt"]["violations"] = json!(["wrong value"]);
    req["receipt"]["verdict"] = json!("reject");
    let rejection = invoke("release_observation", req).unwrap();
    assert_eq!(rejection["reason"], "wrong value");
    assert_eq!(rejection["published"], false);
}
#[test]
fn mismatches_never_confirm_publication() {
    for (path, val) in [
        ("/visible/generation", json!(8)),
        ("/visible/audit_id", json!("a".repeat(64))),
        ("/visible/identity/policy_digest", json!("b".repeat(64))),
        ("/visible/identity/candidate_digest", json!("another draft")),
        ("/visible/identity/expected_rows", json!(234)),
        ("/dataset", json!("refunds")),
        ("/tick", json!(43)),
        ("/scope", json!("tomorrow")),
        ("/receipt/holds", json!(["missing ledger"])),
        ("/receipt/verdict", json!("reject")),
    ] {
        let mut req = sample();
        *req.pointer_mut(path).unwrap() = val;
        assert!(invoke("release_observation", req).is_err(), "{path}");
    }
    let mut req = sample();
    req["receipt"]["verdict"] = json!("hold");
    req["receipt"]["holds"] = json!(["missing ledger"]);
    assert!(invoke("release_observation", req).is_err());
}

#[test]
fn an_identity_requires_independent_confirmation() {
    let mut req = sample();
    req["impact_generation"] = json!(25);
    assert!(invoke("release_observation", req.clone()).is_err());
    req["impact_confirmed"] = json!(true);
    let obs = invoke("release_observation", req).unwrap();
    assert_eq!(obs["impact_generation"], 25);
    assert_eq!(with_prior(obs)["events"][1]["impact_generation"], 25);
}

#[test]
fn routed_release_must_match_schedule_and_original_observation() {
    let mut request = sample();
    request["approved_policy_digest"] = request["receipt"]["identity"]["policy_digest"].clone();
    let obs = invoke("release_observation", request.clone()).unwrap();
    assert_eq!(with_prior(obs.clone())["observation_mode"], "scoped");
    request["approved_policy_digest"] = json!("0".repeat(64));
    assert!(invoke("release_observation", request).is_err());
    for (path, value) in [
        ("/dataset", json!("refunds")),
        ("/scope", json!("tomorrow")),
        ("/scope", Value::Null),
        ("/observations/1/incident", json!(true)),
        ("/observations/1/release", Value::Null),
        ("/observations/1/release/tick", json!(41)),
        ("/observations/1/release/generation", json!(11)),
        ("/observations/1/audit_id", json!("a".repeat(64))),
    ] {
        let mut timeline = schedule(obs.clone());
        *timeline.pointer_mut(path).unwrap() = value;
        assert!(invoke("alert_preview", timeline).is_err(), "{path}");
    }
    let mut stale = obs.clone();
    stale["tick"] = json!(43);
    let mut timeline = schedule(obs);
    timeline["recovery_ticks"] = json!(2);
    timeline["observations"].as_array_mut().unwrap().push(stale);
    assert!(invoke("alert_preview", timeline).is_err());
}

#[test]
fn only_supported_aligned_monitor_decisions_clear_an_episode() {
    let a = audit();
    let series = &a["profiles"]["price_usd.v1"];
    let run = |candidate: Value| {
        let mut windows = series["history"].clone();
        windows.as_array_mut().unwrap().push(candidate);
        invoke(
            "replay",
            json!({"policy":a["contract"]["fields"][0]["policy"],"windows":windows}),
        )
        .unwrap()["decisions"][2]
            .clone()
    };
    let mut request = sample();
    let clean = run(series["published"].clone());
    request["monitor"] = clean.clone();
    assert!(invoke("release_observation", request.clone()).is_err());
    request["incident"] = Value::Null;
    let obs = invoke("release_observation", request.clone()).unwrap();
    assert_eq!(with_prior(obs)["events"][1]["route"], "resolve");
    request["monitor"]["tick"] = json!(41);
    assert!(invoke("release_observation", request.clone()).is_err());

    let mut candidate = series["candidate"].clone();
    candidate["bins"] = json!([600, 300, 100]);
    let first_breach = run(candidate.clone());
    assert_eq!(first_breach["incident"], false);
    assert_eq!(first_breach["status"], "review");
    candidate["complete"] = json!(false);
    let mut gap = clean.clone();
    gap["gap"] = json!(true);
    let mut unsupported = clean;
    unsupported["signals"][0]["value"] = Value::Null;
    for monitor in [first_breach, run(candidate), gap, unsupported.clone()] {
        request["monitor"] = monitor;
        let obs = invoke("release_observation", request.clone()).unwrap();
        assert!(obs["incident"].is_null());
        assert_eq!(with_prior(obs)["events"][1]["route"], "page");
    }
    // Unsupported input must preserve an existing active monitor incident.
    unsupported["signals"][0]["active"] = json!(true);
    request["monitor"] = unsupported;
    let obs = invoke("release_observation", request).unwrap();
    assert_eq!(obs["incident"], true);
    assert_eq!(with_prior(obs)["events"][1]["route"], "page");
}
