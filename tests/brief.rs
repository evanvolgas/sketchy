use serde_json::{Value, json};
use sketchy::{
    brief::{Brief, Query},
    wap::Release,
};

fn example() -> Release {
    serde_json::from_str(include_str!("../examples/wap/release.json")).unwrap()
}

fn read(brief: &Brief, query: Value) -> Value {
    brief.read(serde_json::from_value(query).unwrap()).unwrap()
}

#[test]
fn quiet_output_cannot_hide_a_cross_output_rejection() {
    let release = example();
    let receipt = release.run().unwrap();
    let brief = Brief::new(&release).unwrap();
    let page = brief.read(Query::default()).unwrap();
    assert_eq!(page["snapshot_only"], true);
    for key in ["verdict", "release_id", "receipt_digest"] {
        assert_eq!(page[key], receipt[key]);
    }
    assert_eq!(
        page["identity"]["candidate_commit"],
        release.candidate_commit
    );
    assert_eq!(page["identity"]["truncated"], false);
    assert_eq!(
        page["counts"],
        json!({"violations":1,"holds":0,"warnings":1})
    );
    assert_eq!(page["reasons"][0]["reason"], receipt["violations"][0]);
    assert_eq!(page["reasons"][0]["output"], Value::Null);
    assert_eq!(page["reasons"][1]["output"], "orders");
    assert_eq!(page["reasons"][1]["severity"], "warning");
    let quiet = read(&brief, json!({"output":"payments"}));
    assert_eq!(quiet["verdict"], "reject");
    assert_eq!(quiet["counts"], page["counts"]);
    assert_eq!(quiet["output"]["status"], "pass");
    assert_eq!(quiet["reasons"], json!([]));
    assert_eq!(
        quiet["cross_output"]["first"]["reason"],
        receipt["violations"][0]
    );
    assert_eq!(quiet["next_offset"], Value::Null);
    let body = page.to_string();
    for field in ["profiles", "bins", "candidate_digest", "dataset", "layout"] {
        assert!(!body.contains(field));
    }
}

#[test]
fn separate_reasons_for_failures_missing_evidence_and_wrong_identity() {
    let mut release = example();
    release.limits.insert("missing".into(), 0);
    release.outputs.remove("payments");
    let orders = release.outputs.get_mut("orders").unwrap();
    orders.revision.candidate_digest = "different".into();
    orders.checks.insert("duplicate_keys".into(), 1);
    orders.checks.remove("unit_mismatches");
    let brief = Brief::new(&release).unwrap();
    let full = read(&brief, json!({"limit":20}));
    assert_eq!(
        full["counts"],
        json!({"violations":2,"holds":4,"warnings":1})
    );
    assert_eq!(full["cross_output"]["holds"], 1);
    assert_eq!(full["reasons"][1]["identity_mismatch"], true);
    assert_eq!(full["reasons"][1]["severity"], "reject");
    let orders = read(&brief, json!({"output":"orders"}));
    assert_eq!(orders["output"]["status"], "identity_mismatch");
    assert_eq!(orders["total"], 4);
    assert_eq!(
        orders["reasons"][1]["reason"],
        "identity differs from manifest"
    );
    let missing = read(&brief, json!({"output":"payments"}));
    assert_eq!(missing["output"]["status"], "absent");
    assert_eq!(missing["total"], 1);
    for output in [None, Some("orders")] {
        let mut seen = vec![];
        let mut offset = 0;
        loop {
            let p = read(
                &brief,
                json!({"output":output,"offset":offset,"limit":2,
                "receipt_digest":full["receipt_digest"]}),
            );
            assert_eq!(p["verdict"], "reject");
            seen.extend_from_slice(p["reasons"].as_array().unwrap());
            assert_eq!(
                p["remaining"],
                p["total"].as_u64().unwrap() - seen.len() as u64
            );
            let Some(n) = p["next_offset"].as_u64() else {
                break;
            };
            assert_eq!(n, seen.len() as u64);
            offset = n;
        }
        let expected = if output.is_some() { &orders } else { &full };
        assert_eq!(Value::Array(seen), expected["reasons"]);
    }
}

#[test]
fn wide_snapshot_preserves_aliases_and_bounds_escaped_utf8() {
    let mut r = example();
    let name = "\\".repeat(128);
    let mut audit = r.outputs.remove("orders").unwrap();
    for i in 0..100 {
        let long = format!("{i:03}-{}", "🛒".repeat(70));
        audit.contract.limits.insert(long.clone(), 0);
        audit.checks.insert(long, 1);
    }
    r.outputs.insert(name.clone(), audit);
    let identity = r.manifest.remove("orders").unwrap();
    r.manifest.insert(name.clone(), identity);
    r.base_commit = "\"".repeat(128);
    r.candidate_commit = "🚢".repeat(150);
    let check = "\0".repeat(150);
    r.limits.insert(check.clone(), 0);
    r.checks.insert(check, 2);
    let brief = Brief::new(&r).unwrap();
    for output in [None, Some(&name)] {
        let page = read(&brief, json!({"output":output}));
        assert_eq!(page["identity"]["truncated"], true);
        assert_eq!(page["next_offset"], 5);
        assert_eq!(page["reasons"].as_array().unwrap().len(), 5);
        assert_eq!(page["reasons"][4]["output"], name);
        assert_eq!(page["reasons"][4]["truncated"], true);
        assert!(page.to_string().len() < 3 * 1024);
    }
}

#[test]
fn snapshot_is_pinned_and_queries_fail_closed() {
    let mut r = example();
    r.checks.insert("orphan_payment_keys".into(), 0);
    let prior = Brief::new(&r).unwrap();
    let pass = read(&prior, json!({}));
    assert_eq!(pass["verdict"], "pass");
    assert_eq!(pass["counts"]["warnings"], 1);
    r.checks.clear();
    let next = Brief::new(&r).unwrap();
    assert_eq!(read(&prior, json!({})), pass);
    assert_eq!(read(&next, json!({}))["verdict"], "hold");
    for bad in [
        json!({"receipt_digest":pass["receipt_digest"]}),
        json!({"limit":0}),
        json!({"limit":21}),
        json!({"offset":1}),
        json!({"offset":1,"receipt_digest":null}),
        json!({"offset":usize::MAX}),
        json!({"output":"Orders"}),
    ] {
        assert!(next.read(serde_json::from_value(bad).unwrap()).is_err());
    }
    assert!(serde_json::from_value::<Query>(json!({"path":"other"})).is_err());
    for alias in ["x".repeat(129), "x\ny".into(), " x".into()] {
        let mut r = example();
        r.outputs.remove("orders");
        let identity = r.manifest.remove("orders").unwrap();
        r.manifest.insert(alias, identity);
        assert!(Brief::new(&r).is_err());
    }
}

#[test]
fn long_names_keep_reported_counts_and_revision_suffixes() {
    let mut r = example();
    r.base_commit = "catalog".repeat(20) + "-0001";
    r.candidate_commit = "catalog".repeat(20) + "-0002";
    r.limits.clear();
    r.checks.clear();
    for (suffix, count, limit) in [
        ("tax", Some(11), 0),
        ("total", Some(500), 2),
        ("units", None, 1),
    ] {
        let key = "📦".repeat(90) + suffix;
        r.limits.insert(key.clone(), limit);
        if let Some(n) = count {
            r.checks.insert(key, n);
        }
    }
    let p = read(&Brief::new(&r).unwrap(), json!({}));
    assert!(
        p["identity"]["base_commit"]
            .as_str()
            .unwrap()
            .ends_with("-0001")
    );
    assert!(
        p["identity"]["candidate_commit"]
            .as_str()
            .unwrap()
            .ends_with("-0002")
    );
    for (i, suffix, n, limit) in [
        (0, "tax", Some(11), 0),
        (1, "total", Some(500), 2),
        (2, "units", None, 1),
    ] {
        let reason = &p["reasons"][i];
        assert_eq!(reason["truncated"], true);
        assert!(reason["reason"].as_str().unwrap().contains(suffix));
        assert_eq!(reason["reported"], json!(n));
        assert_eq!(reason["limit"], limit);
    }
}
