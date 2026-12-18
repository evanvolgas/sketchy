use serde_json::{Value, json};
use sketchy::operations::invoke;

fn sample() -> Value {
    let audit = serde_json::from_str(include_str!("../examples/wap/audit.json")).unwrap();
    let receipt = invoke("audit", audit).unwrap();
    json!({"dataset":"orders","scope":"day=2026-12-17","tick":42,
      "visible":{"identity":receipt["identity"], "audit_id":receipt["audit_id"], "generation":9},
      "receipt":receipt, "incident":false,"impact_confirmed":false})
}
fn with_prior(out: Value) -> Value {
    invoke("alert_preview", json!({"owner":"team","dataset":"orders","page_after_ticks":2,"warn_after_ticks":1,
      "last_good_tick":40,"observations":[{"tick":41,"published":false,"reason":"missing heartbeat"}, out]})).unwrap()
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
