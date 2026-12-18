use serde_json::{Value, json};
use sketchy::operations::invoke;

fn sample() -> Value {
    serde_json::from_str(include_str!("../examples/wap/audit.json")).unwrap()
}
fn audit(request: &Value) -> Value {
    invoke("audit", request.clone()).unwrap()
}
fn candidate(request: &mut Value) -> &mut Value {
    &mut request["profiles"]["price_usd.v1"]["candidate"]
}

#[test]
fn review_only_can_pass_and_required_checks_are_strict() {
    let mut a = sample();
    let r = audit(&a);
    assert_eq!(r["verdict"], "pass");
    assert_eq!(r["warnings"].as_array().unwrap().len(), 1);
    a["contract"]["fields"][0]["hold_on_review"] = json!(true);
    assert_eq!(audit(&a)["verdict"], "hold");
    a["checks"]["unit_mismatches"] = json!(1);
    assert_eq!(audit(&a)["verdict"], "reject");
}
#[test]
fn do_not_wait_for_persistence_when_promoting() {
    let mut a = sample();
    candidate(&mut a)["bins"] = json!([750, 220, 30]);
    let r = audit(&a);
    assert_eq!(r["fields"]["price_usd.v1"]["seasonal"]["incident"], false);
    assert_eq!(r["verdict"], "hold");
}
#[test]
fn incomplete_or_unsupported_is_never_a_pass() {
    for pointer in ["/checks", "/profiles"] {
        let mut a = sample();
        *a.pointer_mut(pointer).unwrap() = json!({});
        assert_eq!(audit(&a)["verdict"], "hold");
    }
    for source in ["candidate", "published"] {
        let mut a = sample();
        a["profiles"]["price_usd.v1"][source]["complete"] = json!(false);
        assert_eq!(audit(&a)["verdict"], "hold");
    }
    let mut a = sample();
    a["profiles"]["price_usd.v1"]["history"] = json!([]);
    assert_eq!(audit(&a)["verdict"], "hold");
    candidate(&mut a)["invalid"] = json!(1);
    assert_eq!(audit(&a)["verdict"], "reject");
}
#[test]
fn stale_revisions_and_modified_requests_are_ineligible() {
    let a = sample();
    let r = audit(&a);
    let verify = json!({"audit":a,"current":r["identity"],"audit_id":r["audit_id"]});
    assert_eq!(invoke("recheck", verify.clone()).unwrap()["eligible"], true);
    for ptr in [
        "/current/base_revision",
        "/current/candidate_revision",
        "/current/candidate_digest",
        "/current/scope",
        "/current/policy_digest",
        "/audit_id",
    ] {
        let mut v = verify.clone();
        *v.pointer_mut(ptr).unwrap() = json!("different");
        assert_eq!(invoke("recheck", v).unwrap()["eligible"], false);
    }
    for ptr in [
        "/current/base_generation",
        "/current/tick",
        "/current/expected_rows",
        "/audit/contract/fields/0/max_invalid",
    ] {
        let mut v = verify.clone();
        *v.pointer_mut(ptr).unwrap() = json!(9);
        assert_eq!(invoke("recheck", v).unwrap()["eligible"], false);
    }
}
#[test]
fn append_uses_history_without_same_partition_reference() {
    let mut a = sample();
    a["contract"]["mode"] = json!("append");
    a["contract"]["fields"][0]["max_replacement_shape"] = Value::Null;
    assert!(invoke("audit", a.clone()).is_err());
    a["profiles"]["price_usd.v1"]["published"] = Value::Null;
    assert_eq!(audit(&a)["verdict"], "pass");
    candidate(&mut a)["tick"] = json!(41);
    assert!(invoke("audit", a).is_err());
}

#[test]
fn every_output_and_their_relationship_must_pass() {
    let a = sample();
    let mut b = sample();
    b["revision"]["dataset"] = json!("payments");
    let mut release = json!({
       "base_commit":"base","candidate_commit":"next",
       "manifest":{"orders":audit(&a)["identity"],"payments":audit(&b)["identity"]},
       "outputs":{"orders":a,"payments":b},
       "limits":{"orphans":0},"checks":{"orphans":0}
    });
    let gate = |r: &Value| invoke("audit_release", r.clone()).unwrap()["verdict"].clone();
    assert_eq!(gate(&release), "pass");
    release["checks"]["orphans"] = json!(5);
    assert_eq!(gate(&release), "reject");
    release["checks"] = json!({});
    assert_eq!(gate(&release), "hold");
    release["checks"] = json!({"orphans":0});
    release["manifest"]["orders"]["base_generation"] = json!(99);
    assert_eq!(gate(&release), "hold");
    release["manifest"]["orders"]["base_generation"] = json!(8);
    for (field, original) in [("tick", 42), ("expected_rows", 1000)] {
        release["manifest"]["orders"][field] = json!(original + 1);
        assert_eq!(gate(&release), "hold");
        release["manifest"]["orders"][field] = json!(original);
    }
    release["outputs"]
        .as_object_mut()
        .unwrap()
        .remove("payments");
    assert_eq!(gate(&release), "hold");
}

#[test]
fn gate_exit_code_blocks_an_orchestrator_even_for_valid_json() {
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    for (count, pass) in [(0, true), (1, false)] {
        let mut a = sample();
        a["checks"]["duplicate_keys"] = json!(count);
        let mut child = Command::new(env!("CARGO_BIN_EXE_sketchy"))
            .arg("gate")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(a.to_string().as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert_eq!(output.status.success(), pass);
        assert_eq!(
            serde_json::from_slice::<Value>(&output.stdout).unwrap()["verdict"] == "pass",
            pass
        );
    }
}

#[test]
fn exact_limit_passes_and_unknown_claims_are_refused() {
    let mut a = sample();
    a["contract"]["fields"][0]["max_replacement_shape"] = json!(0.15);
    assert_eq!(audit(&a)["verdict"], "pass");
    candidate(&mut a)["candidate_revision"] = json!("unbound");
    assert!(invoke("audit", a).is_err());
}
#[test]
fn published_columns_must_share_population() {
    let mut a = sample();
    let mut f = a["contract"]["fields"][0].clone();
    f["policy"]["series"] = json!("other");
    a["contract"]["fields"].as_array_mut().unwrap().push(f);
    let mut other = a["profiles"]["price_usd.v1"].clone();
    for v in other["history"].as_array_mut().unwrap() {
        v["series"] = json!("other");
    }
    other["published"]["series"] = json!("other");
    other["candidate"]["series"] = json!("other");
    other["published"]["bins"] = json!([7500, 2400, 100]);
    a["profiles"]["other"] = other;
    assert_eq!(audit(&a)["verdict"], "hold");
}
#[test]
fn conflicting_json_cannot_overwrite_a_failed_check() {
    let input = r#"{"checks":[{"violations":1,"violations":0}]}"#;
    assert!(serde_json::from_str::<sketchy::arguments::Arguments>(input).is_err());
}

#[test]
fn tiny_breaches_keep_the_measurement_and_threshold_distinct() {
    let mut a = sample();
    a["expected_rows"] = json!(200_000_000);
    let p = &mut a["profiles"]["price_usd.v1"];
    for field in ["/history/0", "/history/1", "/published"] {
        p.pointer_mut(field).unwrap()["bins"] = json!([100_000_000, 100_000_000, 0]);
    }
    p["candidate"]["bins"] = json!([100_000_001, 99_999_999, 0]);
    a["contract"]["fields"][0]["policy"]["rules"][0]["threshold"] = json!(1e-9);
    let r = audit(&a);
    let text = r["warnings"][0].as_str().unwrap();
    assert!(text.contains("5e-7 percentage points"), "{text}");
    assert!(!text.contains("0.0000"));
}

#[test]
fn passing_replay_needs_the_publishers_manifest_rules_and_retained_decision() {
    let mut r: Value = serde_json::from_str(include_str!("../examples/wap/release.json")).unwrap();
    r["checks"]["orphan_payment_keys"] = json!(0);
    r["policy_generation"] = json!(10);
    let digest = |release: &Value| {
        invoke("audit_release", release.clone()).unwrap()["receipt_digest"].clone()
    };
    let current = json!({"policy_generation":10,"base_commit":r["base_commit"],"candidate_commit":r["candidate_commit"],
        "manifest":r["manifest"],"limits":r["limits"],"receipt_digest":digest(&r)});
    let verify = |release: &Value, current: &Value| {
        invoke(
            "recheck_release",
            json!({"release":release,"current":current}),
        )
        .unwrap()
    };
    let ok = verify(&r, &current);
    assert_eq!(ok["eligible"], true);
    assert_eq!(ok["atomic_check_still_required"], true);
    let mut restored = current.clone();
    restored["policy_generation"] = json!(12);
    assert_eq!(verify(&r, &restored)["eligible"], false);
    let mut fresh = r.clone();
    fresh["policy_generation"] = json!(12);
    assert_eq!(verify(&fresh, &restored)["retained_receipt_matches"], false);
    restored["receipt_digest"] = digest(&fresh);
    assert_eq!(verify(&fresh, &restored)["eligible"], true);
    fresh.as_object_mut().unwrap().remove("policy_generation");
    restored["receipt_digest"] = digest(&fresh);
    assert_eq!(verify(&fresh, &restored)["eligible"], false);
    let mut uncertain = current.clone();
    uncertain["manifest"]["orders"]["base_generation"] = json!(1u64 << 53);
    assert!(invoke("recheck_release", json!({"release":r,"current":uncertain})).is_err());
    for (path, value) in [
        ("/base_commit", json!("advanced")),
        ("/candidate_commit", json!("superseded")),
        ("/manifest/orders/base_generation", json!(10)),
        ("/manifest/payments/expected_rows", json!(1001)),
        ("/manifest/orders/policy_digest", json!("rotated")),
        ("/limits", json!({"replacement_rule":0})),
        ("/receipt_digest", json!("another-audit")),
    ] {
        let mut changed = current.clone();
        *changed.pointer_mut(path).unwrap() = value;
        let v = verify(&r, &changed);
        assert_eq!(v["audit_verdict"], "pass");
        assert_eq!(v["verdict"], "hold");
        assert_eq!(v["eligible"], false);
    }
    // The auditor genuinely issued a pass, but against a relaxed rule.
    r["checks"]["orphan_payment_keys"] = json!(3);
    r["limits"]["orphan_payment_keys"] = json!(3);
    let mut approved = current.clone();
    approved["receipt_digest"] = digest(&r);
    let v = verify(&r, &approved);
    assert_eq!(v["audit_verdict"], "pass");
    assert_eq!(v["holds"][0], "cross-output contract changed");
    assert_eq!(v["eligible"], false);
    r["limits"]["orphan_payment_keys"] = json!(0);
    assert_eq!(verify(&r, &current)["verdict"], "reject");
    r["checks"] = json!({});
    approved["receipt_digest"] = digest(&r);
    let v = verify(&r, &approved);
    assert_eq!(v["unchanged"], true);
    assert_eq!(v["verdict"], "hold");
    assert_eq!(v["eligible"], false);
}
