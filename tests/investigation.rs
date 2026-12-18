use serde_json::{Value, json};
use sketchy::operations::invoke;

fn replay(mut v: Value) -> Value {
    v["receipt_digest"] =
        invoke("audit_release", v["release"].clone()).unwrap()["receipt_digest"].clone();
    v
}
fn args() -> Value {
    let release: Value =
        serde_json::from_str(include_str!("../examples/wap/release.json")).unwrap();
    replay(json!({"release":release,
        "parents":{"orders":["fx","shop"],"shop":[],"fx":[],"payments":["fx"],"ledger":["exchange"],"exchange":["fx"]},
        "references":{"orders":{"unit_mismatches":"ledger"}}
    }))
}
fn investigate(v: Value) -> Value {
    invoke("investigate_release", v).unwrap()
}

#[test]
fn a_passing_reconciliation_can_share_the_same_bad_exchange_rate() {
    let x = args();
    let result = investigate(x.clone());
    assert_eq!(result["advisory_only"], true);
    assert_eq!(result["release_verdict"], "reject");
    assert_eq!(
        result["violations"],
        json!(["orphan_payment_keys has 3 violations, limit 0"])
    );
    assert_eq!(
        result["common_inputs"]["fx"],
        json!({"flagged":["orders"],"quiet":["payments"],"unresolved":[]})
    );
    assert_eq!(result["comparisons"][0]["result"], "passed");
    assert_eq!(result["comparisons"][0]["shared_inputs"], json!(["fx"]));
    let mut y = x.clone();
    y["parents"]["orders"] = json!(["shop", "fx"]);
    assert_eq!(investigate(y.clone()), result);
    y["parents"]["exchange"] = json!([]);
    let independent = investigate(y.clone());
    assert_ne!(independent["investigation_id"], result["investigation_id"]);
    assert_eq!(
        independent["comparisons"][0]["lineage"],
        "no_declared_overlap"
    );
    y["parents"]["exchange"] = Value::Null;
    assert_eq!(investigate(y)["comparisons"][0]["lineage"], "unknown");
}

#[test]
fn changed_revisions_missing_support_and_silent_output_substitutions() {
    let mut x = args();
    x["release"]["checks"]["orphan_payment_keys"] = json!(0);
    assert!(invoke("investigate_release", x.clone()).is_err());
    assert_eq!(investigate(replay(x.clone()))["release_verdict"], "pass");
    x["release"]["outputs"]["payments"]["revision"]["candidate_digest"] = json!("different");
    let r = investigate(replay(x.clone()));
    assert_eq!(r["release_verdict"], "hold");
    assert_eq!(r["outputs"]["payments"], "identity_mismatch");
    assert_eq!(r["common_inputs"]["fx"]["unresolved"], json!(["payments"]));
    x["release"]["outputs"]
        .as_object_mut()
        .unwrap()
        .remove("payments");
    x["release"]["outputs"]["orders"]["checks"]
        .as_object_mut()
        .unwrap()
        .remove("unit_mismatches");
    let r = investigate(replay(x));
    assert_eq!(r["outputs"]["payments"], "absent");
    assert_eq!(r["comparisons"][0]["result"], "missing");
    assert_eq!(r["release_verdict"], "hold");
}

#[test]
fn unbound_references_and_invalid_lineage_are_errors() {
    for (path, value) in [
        ("/parents/fx", json!(["ledger"])),
        ("/parents/fx", json!(["absent"])),
        ("/parents/ledger", json!(["orders"])), // leaves exchange disconnected
        ("/parents/ledger", json!(["exchange", "exchange"])),
        ("/references/orders", json!({"typo":"ledger"})),
        ("/references/orders/unit_mismatches", json!("typo")),
    ] {
        let mut x = args();
        *x.pointer_mut(path).unwrap() = value;
        assert!(invoke("investigate_release", x).is_err(), "{path}");
    }
}

#[test]
fn a_matching_release_id_cannot_authenticate_the_original_warnings() {
    let mut x = args();
    x["receipt_digest"] =
        invoke("audit_release", x["release"].clone()).unwrap()["release_id"].clone();
    assert!(invoke("investigate_release", x).is_err());
}

#[test]
fn unresolved_checks_preserve_reasons_and_incomplete_reference_paths() {
    let mut x = args();
    x["release"]["outputs"]["orders"]["checks"]
        .as_object_mut()
        .unwrap()
        .remove("duplicate_keys");
    x["release"]["outputs"]
        .as_object_mut()
        .unwrap()
        .remove("payments");
    x["parents"]["exchange"] = json!(["payments"]);
    x["parents"]["payments"] = json!([]);
    let out = investigate(replay(x.clone()));
    assert_eq!(
        out["findings"]["orders"]["holds"],
        json!(["missing check duplicate_keys"])
    );
    assert_eq!(out["comparisons"][0]["lineage"], "unknown");
    assert_eq!(out["comparisons"][0]["result"], "unresolved_reference");
    assert_eq!(
        out["comparisons"][0]["unresolved_outputs"],
        json!(["payments"])
    );
    x["parents"]["payments"] = json!(["fx"]);
    let out = investigate(replay(x));
    assert_eq!(
        out["common_inputs"]["fx"]["unresolved"],
        json!(["orders", "payments"])
    );
}
