use serde_json::{Value, json};
use std::{
    io::Write,
    process::{Command, Stdio},
};
fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_sketchy"))
}

#[test]
fn offline_walkthrough_runs_without_external_files() {
    let result = bin()
        .current_dir(std::env::temp_dir())
        .args(["demo", "--json"])
        .output()
        .unwrap();
    assert!(result.status.success());
    let v: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(v["dbt_build"], "pass");
    assert_eq!(v["after_price_swap"]["shape"], 0.0);
    assert_eq!(v["after_price_swap"]["ledger_errors"], 2);
    assert_eq!(v["after_price_swap"]["net_cents"], 0);
    assert_eq!(v["after_price_swap"]["absolute_cents"], 200);
    assert_eq!(v["after_price_swap"]["verdict"], "reject");
    assert_eq!(v["corrected"]["verdict"], "pass");
    assert_eq!(v["published"], false);
}

#[test]
fn release_status_is_visible_without_parsing_nested_decisions() {
    let mut cmd = bin()
        .args(["gate", "release"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    cmd.stdin
        .take()
        .unwrap()
        .write_all(include_bytes!("../examples/wap/release.json"))
        .unwrap();
    let out = cmd.wait_with_output().unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8(out.stderr)
            .unwrap()
            .starts_with("REJECT — orphan_payment_keys")
    );
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["verdict"], "reject");
    assert_eq!(v["receipts"]["orders"]["verdict"], "pass");
}
#[test]
fn help_and_schema_discovery() {
    for args in [
        &["gate", "--help"][..],
        &["call", "--help"],
        &["--version"],
        &["tools", "--list"],
    ] {
        let out = bin().args(args).output().unwrap();
        assert!(out.status.success());
        assert!(!out.stdout.is_empty());
    }
    let out = bin().args(["tools", "dbt_review"]).output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&out.stdout).unwrap()["inputSchema"]["type"],
        json!("object")
    );
}
#[cfg(feature = "postgres")]
#[test]
fn collector_authority_covers_scope_and_independent_test_set() {
    let mut spec: Value =
        serde_json::from_str(include_str!("../integrations/pilot/orders.json")).unwrap();
    let mut policy = json!({"model":"model.demo.orders","tests":["test.demo.keys","test.demo.ledger"],
        "database":"sketchy","alias":"orders","schema":"draft_42","invocation_id":"test-one"});
    let digest = |spec: &Value, p: &Value| {
        let job: sketchy::pg::Job = serde_json::from_value(spec.clone()).unwrap();
        job.policy_digest(Some(&serde_json::from_value(p.clone()).unwrap()))
    };
    let approved = digest(&spec, &policy).unwrap();
    let mut rolling = spec.clone();
    rolling["tick"] = json!(43);
    rolling["training"] = json!([{"tick":41,"expected_rows":998},{"tick":42,"expected_rows":999}]);
    assert_eq!(approved, digest(&rolling, &policy).unwrap());
    rolling["training"][0]["tick"] = json!(40);
    assert_ne!(approved, digest(&rolling, &policy).unwrap());
    rolling["training"] = spec["training"].clone();
    assert_ne!(approved, digest(&rolling, &policy).unwrap());
    rolling["tick"] = json!(42);
    rolling["approved_reference_digest"] = json!("a".repeat(64));
    assert_ne!(approved, digest(&rolling, &policy).unwrap());
    rolling["approved_reference_digest"] = json!("bad pin");
    assert!(digest(&rolling, &policy).is_err());
    policy["invocation_id"] = json!("test-two");
    policy["tests"].as_array_mut().unwrap().reverse();
    assert_eq!(approved, digest(&spec, &policy).unwrap());
    policy["tests"].as_array_mut().unwrap().pop();
    assert_ne!(approved, digest(&spec, &policy).unwrap());
    let modified = digest(&spec, &policy).unwrap();
    spec["ledger"] = json!("other.ledger");
    assert_ne!(modified, digest(&spec, &policy).unwrap());
    spec["ledger"] = spec["candidate"].clone();
    assert!(digest(&spec, &policy).is_err());
}

#[cfg(feature = "postgres")]
#[test]
fn a_publisher_can_require_ledger_closure_and_a_specific_version() {
    let mut spec: Value =
        serde_json::from_str(include_str!("../integrations/pilot/orders.json")).unwrap();
    spec["contract"]["limits"]
        .as_object_mut()
        .unwrap()
        .remove("dbt_build");
    let digest = |j: &Value| {
        serde_json::from_value::<sketchy::pg::Job>(j.clone())
            .unwrap()
            .policy_digest(None)
    };
    let legacy = digest(&spec).unwrap();
    spec["ledger_guard"] = json!({"manifest":"input.closes","version":1});
    let first = digest(&spec).unwrap();
    assert_ne!(first, legacy);
    spec["ledger_guard"]["version"] = json!(2);
    assert_ne!(digest(&spec).unwrap(), first);
    spec["ledger_guard"]["version"] = json!(0);
    assert!(digest(&spec).is_err());
    spec["ledger_guard"] = json!({"manifest":spec["ledger"],"version":1});
    assert!(digest(&spec).is_err());
}
