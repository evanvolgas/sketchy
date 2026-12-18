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
