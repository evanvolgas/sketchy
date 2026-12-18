use serde_json::{Value, json};
use sketchy::operations::invoke;

fn request() -> Value {
    json!({
        "candidate":{"dialect":"postgres","relation":"draft","tick_column":"tick"},
        "reference":{"dialect":"postgres","relation":"ledger","tick_column":"tick"},
        "keys":[{"column":"id","kind":"integer"}],
        "fields":[{"column":"customer","kind":"integer"},{"column":"amount","kind":"integer"}],
        "tick":42, "expected_rows":3
    })
}

fn run(v: Value) -> Value {
    invoke("sql_reconcile", v).unwrap()
}
fn decode(row: Value) -> Value {
    let mut req = request();
    req["plan_id"] = run(req.clone())["plan_id"].clone();
    req["row"] = row;
    req["complete"] = true.into();
    req
}

#[test]
fn independent_reference_is_required_for_any_check_credit() {
    let mut ok = decode(json!([3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0]));
    assert_eq!(run(ok.clone())["checks"]["reconciliation_errors"], 0);
    ok["complete"] = false.into();
    assert_eq!(run(ok.clone())["checks"], json!({}));
    for row in [
        json!([3, 3, 0, 0, 0, 1, 1, 2, 0, 1, 1, 0, 0, 0]),
        json!([3, 3, 0, 1, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0]),
        json!([3, 2, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0]),
    ] {
        let out = run(decode(row));
        assert_eq!(out["status"], "invalid_reference");
        assert_eq!(out["checks"], json!({}));
    }
    let mut switched = ok.clone();
    switched["candidate"]["dialect"] = json!("snowflake");
    switched["reference"]["dialect"] = json!("snowflake");
    assert!(invoke("sql_reconcile", switched).is_err());
    ok["expected_rows"] = json!(2);
    assert!(invoke("sql_reconcile", ok).is_err());
}

#[test]
fn one_key_cannot_be_counted_twice_or_silently_disappear() {
    let out = run(decode(json!([3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 3, 2, 2, 1])));
    assert_eq!(out["checks"]["reconciliation_errors"], 2);
    assert_eq!(out["field_mismatches"], json!({"amount":1,"customer":2}));
    for row in [
        json!([3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 2, 1]),
        json!([3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 3, 2, 0, 1]),
        json!([3, 3, 0, 0, 0, 0, 1, 1, 0, 0, 2, 1, 1, 1]),
        json!([3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 1]),
        json!([3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0]),
        json!([u64::MAX, 3, u64::MAX, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0]),
    ] {
        assert!(invoke("sql_reconcile", decode(row)).is_err());
    }
}

#[test]
fn dialects_preserve_text_and_iceberg_versions() {
    for dialect in ["postgres", "mysql", "snowflake", "iceberg", "bigquery"] {
        let mut req = request();
        for (k, v) in [("candidate", "11"), ("reference", "12")] {
            req[k]["dialect"] = json!(dialect);
            if dialect == "iceberg" {
                req[k]["snapshot_id"] = json!(v);
            }
        }
        req["fields"][0]["kind"] = json!("text");
        let plan = run(req.clone());
        let sql = plan["sql"].as_str().unwrap();
        assert!(sql.starts_with("SELECT ") && !sql.contains(';'));
        assert!(sql.contains("COUNT(DISTINCT v0)"));
        assert_eq!(
            sql.matches("FOR VERSION AS OF").count(),
            if dialect == "iceberg" { 2 } else { 0 }
        );
        req["fields"][0]["column"] = json!("id");
        assert!(invoke("sql_reconcile", req).is_err());
    }
    for (key, val) in [
        ("/reference/relation", "draft"),
        ("/reference/dialect", "mysql"),
        ("/keys/0/column", "x,y"),
        ("/keys/0/column", "tick"),
    ] {
        let mut req = request();
        *req.pointer_mut(key).unwrap() = json!(val);
        assert!(invoke("sql_reconcile", req).is_err());
    }
}

#[cfg(feature = "history")]
#[test]
fn generated_integer_query_reports_swaps_and_quarantines_ambiguous_keys() {
    let db = rusqlite::Connection::open_in_memory().unwrap();
    db.execute_batch(
        "CREATE TABLE ledger(tick INTEGER,id INTEGER,customer INTEGER,amount INTEGER);
      INSERT INTO ledger VALUES(42,1,100,NULL),(42,2,200,900),(42,3,300,500),(41,4,400,700);
      CREATE TABLE draft AS SELECT * FROM ledger;
      UPDATE draft SET customer=300-customer WHERE id IN(1,2);
      UPDATE draft SET amount=NULL WHERE id=2;",
    )
    .unwrap();
    let sql = run(request())["sql"].as_str().unwrap().to_owned();
    let query = || {
        db.query_row(&sql, [], |row| {
            (0..14)
                .map(|i| row.get::<_, i64>(i))
                .collect::<rusqlite::Result<Vec<_>>>()
        })
        .unwrap()
    };
    assert_eq!(query(), [3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 3, 2, 2, 1]);
    db.execute_batch("INSERT INTO draft VALUES(42,1,100,80),(42,NULL,200,450),(42,4,100,60); DELETE FROM draft WHERE id=2;").unwrap();
    assert_eq!(query(), [5, 3, 1, 0, 1, 0, 2, 1, 1, 1, 1, 0, 0, 0]);
    let out = run(decode(json!(query())));
    assert_eq!(out["checks"]["reconciliation_errors"], 4);
}

#[test]
fn an_implicit_namespace_cannot_disguise_self_comparison() {
    for (a, b) in [("public.draft", "draft"), ("orders", "public.ORDERS")] {
        let mut v = request();
        v["candidate"]["relation"] = json!(a);
        v["reference"]["relation"] = json!(b);
        assert!(invoke("sql_reconcile", v).is_err());
    }
    let mut v = request();
    v["candidate"] = json!({"dialect":"iceberg","relation":"catalog.new.orders","snapshot_id":"017","tick_column":"tick"});
    v["reference"] = json!({"dialect":"iceberg","relation":"new.orders","snapshot_id":"17","tick_column":"tick"});
    assert!(invoke("sql_reconcile", v.clone()).is_err());
    v["reference"]["snapshot_id"] = json!("16");
    assert!(
        run(v)["sql"]
            .as_str()
            .unwrap()
            .contains("FOR VERSION AS OF 16")
    );
}

fn foreign() -> Value {
    json!({
        "child":{"dialect":"postgres","relation":"payments","tick_column":"period"},
        "parent":{"dialect":"postgres","relation":"orders","tick_column":"tick"},
        "keys":[{"child":"order_id","parent":"id","kind":"integer"}],
        "tick":42,"expected_child_rows":6,"expected_parent_rows":3
    })
}

#[test]
fn foreign_key_checks_require_complete_unambiguous_inputs() {
    let mut req = foreign();
    let plan = invoke("sql_references", req.clone()).unwrap();
    req["plan_id"] = plan["plan_id"].clone();
    req["complete"] = json!(true);
    req["row"] = json!([6, 3, 1, 0, 0, 0, 1, 3, 0, 2]);
    let decode = |v: Value| invoke("sql_references", v).unwrap();
    let x = decode(req.clone());
    assert_eq!(x["checks"], json!({"orphan_keys":1,"null_child_rows":1}));
    assert_eq!(x["counts"]["orphan_rows"], 3);
    for row in [
        json!([6, 3, 0, 0, 0, 0, 0, 0, 0, 5]),
        json!([6, 3, 0, 0, 0, 0, 3, 1, 0, 5]),
        json!([6, 3, 0, 0, 1, 1, 0, 0, 1, 5]),
        json!([6, 3, 0, 3, 0, 0, 0, 0, 0, 6]),
        json!([6, 3, u64::MAX, 0, 0, 0, 1, 1, 0, 6]),
    ] {
        let mut q = req.clone();
        q["row"] = row;
        assert!(invoke("sql_references", q).is_err());
    }
    for (ptr, v) in [
        ("/tick", json!(41)),
        ("/expected_parent_rows", json!(8)),
        ("/keys/0/child", json!("period")),
        ("/keys/0/parent", json!("a+b")),
        ("/keys/0/parent", json!("order_id")),
        ("/parent/relation", json!("payments")),
    ] {
        let mut q = req.clone();
        *q.pointer_mut(ptr).unwrap() = v;
        assert!(invoke("sql_references", q).is_err());
    }
    for row in [
        json!([6, 3, 0, 0, 1, 2, 0, 0, 4, 2]),
        json!([6, 3, 0, 1, 0, 0, 0, 0, 0, 6]),
        json!([5, 3, 0, 0, 0, 0, 0, 0, 0, 5]),
        json!([6, 2, 0, 0, 0, 0, 0, 0, 0, 6]),
    ] {
        let mut q = req.clone();
        q["row"] = row;
        assert_eq!(decode(q)["checks"], json!({}));
    }
    req["complete"] = json!(false);
    assert_eq!(decode(req)["checks"], json!({}));
}

#[cfg(feature = "history")]
#[test]
fn foreign_key_plan_accepts_split_payments_and_separates_key_and_row_counts() {
    let db = rusqlite::Connection::open_in_memory().unwrap();
    db.execute_batch(
        "CREATE TABLE orders(tick INTEGER,id INTEGER);
    INSERT INTO orders VALUES(42,1),(42,2),(42,3),(41,4);
    CREATE TABLE payments(period INTEGER,order_id INTEGER);
    INSERT INTO payments VALUES(42,1),(42,1),(42,4),(42,4),(42,4),(42,NULL),(41,2);",
    )
    .unwrap();
    let plan = invoke("sql_references", foreign()).unwrap();
    let counts = || {
        db.query_row(plan["sql"].as_str().unwrap(), [], |r| {
            (0..10)
                .map(|i| r.get::<_, i64>(i))
                .collect::<rusqlite::Result<Vec<_>>>()
        })
        .unwrap()
    };
    assert_eq!(counts(), [6, 3, 1, 0, 0, 0, 1, 3, 0, 2]);
    db.execute_batch("INSERT INTO orders VALUES(42,1),(42,NULL);")
        .unwrap();
    assert_eq!(counts(), [6, 5, 1, 1, 1, 2, 1, 3, 2, 0]);
}

#[test]
fn attached_reference_evidence_is_required_when_the_publisher_pins_a_plan() {
    use sketchy::brief::{Brief, Query};
    let mut q: Value =
        serde_json::from_str(include_str!("../examples/wap/references.json")).unwrap();
    let id = invoke("sql_references", q.clone()).unwrap()["plan_id"].clone();
    q["plan_id"] = id.clone();
    q["complete"] = json!(true);
    q["row"] = json!([1000, 1000, 0, 0, 0, 0, 3, 4, 0, 996]);
    let mut r: Value = serde_json::from_str(include_str!("../examples/wap/release.json")).unwrap();
    r["limits"] = json!({"null_child_rows":0,"orphan_keys":0});
    r["policy_generation"] = json!(11);
    r["checks"] = json!({});
    r["foreign_key"] = q;
    let check = |v: &Value| invoke("audit_release", v.clone());
    let brief = |v: &Value| {
        Brief::new(&serde_json::from_value(v.clone()).unwrap())
            .unwrap()
            .read(Query::default())
            .unwrap()
    };
    let bad = check(&r).unwrap();
    assert_eq!(bad["verdict"], "reject");
    assert_eq!(bad["foreign_key"]["counts"]["orphan_rows"], 4);
    assert_eq!(brief(&r)["reasons"][0]["reported"], 3);
    for (path, val) in [
        ("/candidate_commit", json!("replayed")),
        ("/foreign_key/binding/parent_output", json!("missing")),
        ("/foreign_key/parent/relation", json!("replacement")),
        ("/checks", json!({"orphan_keys":0})),
        ("/limits", json!({"orphan_keys":0})),
        ("/foreign_key/complete", Value::Null),
        ("/manifest/orders/expected_rows", json!(500)),
        ("/manifest/payments/tick", json!(41)),
    ] {
        let mut other = r.clone();
        *other.pointer_mut(path).unwrap() = val;
        assert!(check(&other).is_err(), "{path}");
    }
    r["foreign_key"]["complete"] = json!(false);
    assert_eq!(check(&r).unwrap()["verdict"], "hold");
    assert_eq!(
        brief(&r)["cross_output"]["foreign_key_status"],
        "incomplete"
    );
    r["foreign_key"]["complete"] = json!(true);
    r["foreign_key"]["row"] = json!([1000, 1000, 0, 0, 0, 0, 0, 0, 0, 1000]);
    let verify = |v: &Value, plan: Value| {
        let result = check(v).unwrap();
        invoke(
            "recheck_release",
            json!({"release":v,"current":{
                "base_commit":v["base_commit"],"candidate_commit":v["candidate_commit"],
                "policy_generation":11,"manifest":v["manifest"],"limits":v["limits"],
                "receipt_digest":result["receipt_digest"],"foreign_key_plan_id":plan
            }}),
        )
        .unwrap()
    };
    assert_eq!(verify(&r, id.clone())["eligible"], true);
    assert_eq!(verify(&r, Value::Null)["eligible"], false);
    r["foreign_key"] = Value::Null;
    r["checks"] = r["limits"].clone();
    assert_eq!(verify(&r, id)["eligible"], false);
}

fn ledger_audit() -> Value {
    let mut a: Value = serde_json::from_str(include_str!("../examples/wap/audit.json")).unwrap();
    a["contract"]["limits"]["reconciliation_errors"] = json!(0);
    let mut q = request();
    q["expected_rows"] = a["expected_rows"].clone();
    q["binding"] = json!({"revision":a["revision"],"reference_revision":"ledger-42"});
    q["plan_id"] = run(q.clone())["plan_id"].clone();
    q["row"] = json!([1000, 1000, 0, 0, 0, 0, 0, 0, 0, 0, 1000, 0, 0, 0]);
    q["complete"] = json!(true);
    a["reconciliation"] = q;
    a
}

#[test]
fn ledger_coverage_and_plan_are_part_of_the_publication_decision() {
    let mut a = ledger_audit();
    let audit = |a: &Value| invoke("audit", a.clone()).unwrap();
    let approved = audit(&a);
    assert_eq!(approved["verdict"], "pass");
    assert_eq!(
        approved["identity"]["reconciliation_plan_id"],
        a["reconciliation"]["plan_id"]
    );
    for path in [
        "/binding/reference_revision",
        "/binding/revision/candidate_digest",
        "/fields/0/column",
        "/candidate/relation",
    ] {
        let mut altered = a.clone();
        *altered["reconciliation"].pointer_mut(path).unwrap() = json!("different");
        assert!(invoke("audit", altered).is_err());
    }
    a["reconciliation"]["complete"] = json!(false);
    let pending = audit(&a);
    assert_eq!(pending["verdict"], "hold");
    assert_eq!(pending["reconciliation"]["status"], "incomplete");
    a["reconciliation"]["complete"] = json!(true);
    a["reconciliation"]["row"] = json!([999, 1000, 0, 0, 0, 0, 0, 0, 1, 0, 999, 0, 0, 0]);
    assert_eq!(audit(&a)["verdict"], "hold");
    a["reconciliation"]["row"] = json!([1000, 1000, 0, 0, 0, 0, 0, 0, 0, 0, 1000, 2, 2, 1]);
    let rejected = audit(&a);
    assert_eq!(rejected["verdict"], "reject");
    assert_eq!(
        rejected["reconciliation"]["checks"]["reconciliation_errors"],
        2
    );
    a["checks"]["reconciliation_errors"] = json!(0);
    assert!(invoke("audit", a.clone()).is_err());
    a.as_object_mut().unwrap().remove("reconciliation");
    let downgraded = audit(&a);
    assert_eq!(downgraded["verdict"], "pass");
    let v = invoke(
        "recheck",
        json!({"current":approved["identity"],"audit":a,
        "audit_id":downgraded["audit_id"]}),
    )
    .unwrap();
    assert_eq!(v["eligible"], false);
}

#[test]
fn lineage_reads_the_same_bound_key_counts_as_the_gate() {
    let mut r: Value = serde_json::from_str(include_str!("../examples/wap/release.json")).unwrap();
    let mut a = ledger_audit();
    a["reconciliation"]["row"] = json!([1000, 1000, 0, 0, 0, 0, 0, 0, 0, 0, 1000, 2, 2, 1]);
    r["manifest"]["orders"] = invoke("audit", a.clone()).unwrap()["identity"].clone();
    r["outputs"]["orders"] = a;
    let pin = invoke("audit_release", r.clone()).unwrap()["receipt_digest"].clone();
    let report = invoke(
        "investigate_release",
        json!({"receipt_digest":pin,"release":r,
        "parents":{"orders":[],"payments":[],"ledger":[]},
        "references":{"orders":{"reconciliation_errors":"ledger"}}}),
    )
    .unwrap();
    assert_eq!(report["comparisons"][0]["result"], "failed");
    assert_eq!(report["comparisons"][0]["violations"], 2);
}
