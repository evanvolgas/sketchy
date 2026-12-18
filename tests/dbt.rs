use serde_json::{Value, json};
use sketchy::operations::invoke;
const MODEL: &str = "model.shop.orders";
const TEST: &str = "test.shop.unique_orders";
fn input() -> Value {
    let relation = r#""shop"."draft42"."orders""#;
    json!({
        "policy":{"model":MODEL,"tests":[TEST],"database":"shop","schema":"draft42","alias":"orders","invocation_id":"demo"},
        "exit_code":0,
        "manifest":{"metadata":{"dbt_schema_version":"https://schemas.getdbt.com/dbt/manifest/v12.json","dbt_version":"1.11.17","adapter_type":"postgres","invocation_id":"demo"},
            "nodes":{
                (MODEL):{"unique_id":MODEL,"resource_type":"model","config":{"enabled":true,"materialized":"table"},"database":"shop","schema":"draft42","alias":"orders","relation_name":relation,"compiled":true,"compiled_code":"select 1"},
                (TEST):{"unique_id":TEST,"resource_type":"test","config":{"enabled":true,"fail_calc":"count(*)"},"depends_on":{"nodes":[MODEL]},"compiled":true,"compiled_code":"select 1 where false"}
            }},
        "run_results":{"metadata":{"dbt_schema_version":"https://schemas.getdbt.com/dbt/run-results/v6.json","dbt_version":"1.11.17","invocation_id":"demo"},
            "args":{"which":"build","empty":false,"defer":false},
            "results":[
                {"unique_id":MODEL,"status":"success","relation_name":relation,"compiled":true,"compiled_code":"select 1","failures":null},
                {"unique_id":TEST,"status":"pass","compiled":true,"compiled_code":"select 1 where false","failures":0}
            ]}
    })
}
#[test]
fn success_requires_full_execution_and_approved_statements() {
    let mut req = input();
    let a = invoke("dbt_review", req.clone()).unwrap();
    assert_eq!(a["verdict"], "pass");
    assert_eq!(a["checks"][TEST], 0);
    req["policy"]["compiled_sha256"] = a["compiled_sha256"].clone();
    assert_eq!(
        invoke("dbt_review", req.clone()).unwrap()["verdict"],
        "pass"
    );
    req["manifest"]["nodes"][TEST]["compiled_code"] = json!("select 2 where false");
    req["run_results"]["results"][1]["compiled_code"] = json!("select 2 where false");
    assert_eq!(invoke("dbt_review", req).unwrap()["verdict"], "hold");
}
#[test]
fn fail_closed_on_missing_or_incomplete_evidence() {
    for (path, replacement) in [
        ("/policy/invocation_id", Value::Null),
        ("/exit_code", json!(1)),
        ("/run_results/metadata/invocation_id", json!("prior")),
        ("/run_results/args/empty", json!(true)),
        ("/run_results/args/defer", json!(true)),
        ("/run_results/results/0/relation_name", json!("production")),
        ("/run_results/results/1/status", json!("skipped")),
        ("/run_results/results/1/failures", Value::Null),
        (
            "/manifest/nodes/test.shop.unique_orders/config/fail_calc",
            json!("0"),
        ),
        (
            "/manifest/nodes/test.shop.unique_orders/depends_on/nodes",
            json!([]),
        ),
        (
            "/manifest/nodes/model.shop.orders/config/materialized",
            json!("view"),
        ),
    ] {
        let mut req = input();
        *req.pointer_mut(path).unwrap() = replacement;
        assert_eq!(
            invoke("dbt_review", req).unwrap()["verdict"],
            "hold",
            "{path}"
        );
    }
    let mut req = input();
    req["run_results"]["results"].as_array_mut().unwrap().pop();
    let report = invoke("dbt_review", req).unwrap();
    assert_eq!(report["verdict"], "hold");
    assert_eq!(report["checks"], json!({}));
}
#[test]
fn positive_count_rejects_even_on_green_build_and_repeated_results_error() {
    for status in ["pass", "warn", "fail"] {
        let mut req = input();
        req["run_results"]["results"][1]["status"] = json!(status);
        req["run_results"]["results"][1]["failures"] = json!(3);
        assert_eq!(invoke("dbt_review", req).unwrap()["verdict"], "reject");
    }
    let mut req = input();
    let rows = req["run_results"]["results"].as_array_mut().unwrap();
    rows.push(rows[1].clone());
    assert!(invoke("dbt_review", req).is_err());
}
