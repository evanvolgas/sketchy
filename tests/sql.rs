use serde_json::{Value, json};
use sketchy::sql::{Dialect, Plan};
use sketchy::{Policy, operations::invoke};

fn policy(categorical: bool) -> Policy {
    let layout = if categorical {
        json!({"column":"country","levels":["UK","uk","UK ","È","O'Reilly"]})
    } else {
        json!({"column":"price","cuts":[-1.5,0,0.2,10]})
    };
    serde_json::from_value(json!({
        "series":"orders", "layout":layout, "train":2, "min_rows":1, "period":1,
        "open_after":2, "close_after":2,
        "rules":[{"signal":"shape","threshold":0.2,"action":"review"}]
    }))
    .unwrap()
}

fn plan(dialect: Dialect) -> Plan {
    Plan {
        dialect,
        relation: "orders".into(),
        tick_column: "window_id".into(),
        snapshot_id: (dialect == Dialect::Iceberg).then(|| "8954597067493422955".into()),
    }
}

fn history(plan: &Plan) -> Value {
    json!({"plan":plan, "series":"orders.price", "layout":policy(false).layout, "first":1, "last":48})
}

#[test]
fn grouped_history_feeds_learning_without_a_policy() {
    for d in [
        Dialect::Postgres,
        Dialect::MySql,
        Dialect::BigQuery,
        Dialect::Snowflake,
        Dialect::Iceberg,
    ] {
        let mut args = history(&plan(d));
        let query = invoke("sql_history", args.clone()).unwrap();
        let sql = query["sql"].as_str().unwrap();
        assert_eq!(sql.matches("SELECT ").count(), 1);
        assert!(sql.contains("BETWEEN 1 AND 48\nGROUP BY") && sql.contains("\nORDER BY"));
        assert_eq!(sql.contains("FOR VERSION AS OF"), d == Dialect::Iceberg);
        args["plan_id"] = query["plan_id"].clone();
        args["complete"] = json!(true);
        args["rows"] = json!(
            (1..=48)
                .map(|tick| [tick, 1001, 1, 0, 50, 50, 500, 300, 100])
                .collect::<Vec<_>>()
        );
        let fit = invoke("sql_history", args).unwrap();
        assert_eq!(
            fit["history"][47],
            json!({"tick":48,"bins":[50,50,500,300,100],"nulls":1,"invalid":0})
        );
        assert_eq!(invoke("learn", fit).unwrap()["through_tick"], 48);
    }
}

#[test]
fn grouped_history_rejects_mixed_incomplete_or_inconsistent_results() {
    let mut args = history(&plan(Dialect::Iceberg));
    let id = invoke("sql_history", args.clone()).unwrap()["plan_id"].clone();
    args["rows"] = json!(
        (1..=48)
            .map(|tick| [tick, 100, 0, 0, 0, 0, 50, 50, 0])
            .collect::<Vec<_>>()
    );
    assert!(invoke("sql_history", args.clone()).is_err());
    args["complete"] = json!(true);
    args["plan_id"] = id;
    for (key, bad) in [
        ("/series", json!("other")),
        ("/plan/snapshot_id", json!(null)),
        ("/plan/snapshot_id", json!("123")),
        ("/complete", json!(false)),
        ("/rows", json!([])),
        ("/rows/1", json!([])),
        ("/rows/1/0", json!(1)),
        ("/rows/1/1", json!(99)),
        ("/rows/1/4", json!(u64::MAX)),
        ("/rows/1", json!([2, 0, 0, 0, 0, 0, 0, 0, 0])),
    ] {
        let mut broken = args.clone();
        *broken.pointer_mut(key).unwrap() = bad;
        assert!(invoke("sql_history", broken).is_err(), "{key}");
    }
    for last in [0, 47, 2049, u64::MAX] {
        let mut request = history(&plan(Dialect::Postgres));
        request["last"] = json!(last);
        assert!(invoke("sql_history", request).is_err());
    }
}

#[test]
fn one_statement_with_consistent_counts() {
    let mut price = policy(false);
    price.series = "orders.price".into();
    let policies = [price, policy(true)];
    for dialect in [
        Dialect::Postgres,
        Dialect::MySql,
        Dialect::Snowflake,
        Dialect::BigQuery,
        Dialect::Iceberg,
    ] {
        let p = plan(dialect);
        let sql = p.batch_query(&policies, 42).unwrap();
        assert_eq!(sql.matches("\nFROM ").count(), 1);
        assert_eq!(sql.matches("COUNT(*)").count(), 1);
        let mut row = [8, 1, 0, 1, 2, 1, 1, 2, 1, 0, 1, 1, 1, 1, 1, 2];
        let windows = p.batch_decode(&policies, 42, &row, false).unwrap();
        assert_eq!(windows.len(), 2);
        assert!(windows.iter().all(|w| !w.complete));
        assert_eq!(windows[1].counts.bins, [1, 1, 1, 1, 1, 2]);
        row[15] = 1;
        assert!(p.batch_decode(&policies, 42, &row, true).is_err());
    }
}

#[test]
fn renders_typed_expressions_and_keeps_labels_out_of_sql_syntax() {
    for (dialect, float_test, bytes_test, tick_column) in [
        (
            "postgres",
            "AS DOUBLE PRECISION",
            "convert_to(",
            "\"window_id\"",
        ),
        ("mysql", "AS DOUBLE", "USING utf8mb4", "`window_id`"),
        ("bigquery", "IS_NAN(", "AS BYTES", "`window_id`"),
        ("snowflake", "AS FLOAT", "'UTF-8'", "\"window_id\""),
        ("iceberg", "is_finite(", "to_utf8(", "\"window_id\""),
    ] {
        let p = plan(serde_json::from_value(json!(dialect)).unwrap());
        let numeric = p.query(&policy(false), 42).unwrap();
        assert!(numeric.contains(float_test));
        assert!(numeric.ends_with(&format!("WHERE {tick_column} = 42")));
        assert!(numeric.contains("AS sk_bin_4"));
        let mut cat_policy = policy(true);
        cat_policy
            .layout
            .levels
            .push("'); DELETE FROM orders; --".into());
        let categories = p.query(&cat_policy, 42).unwrap();
        assert!(categories.contains(bytes_test));
        assert!(categories.contains("4F275265696C6C79"));
        assert!(!categories.contains("DELETE") && !categories.contains(';'));
        assert!(categories.contains("AS sk_bin_6"));
    }
}

#[test]
fn requires_exact_snapshot_and_validates_all_names() {
    let mut p = plan(Dialect::Iceberg);
    p.relation = "lake.raw.orders".into();
    let mut policy = policy(false);
    assert!(
        p.query(&policy, 37)
            .unwrap()
            .contains("FROM \"lake\".\"raw\".\"orders\" FOR VERSION AS OF 8954597067493422955")
    );
    p.snapshot_id = None;
    assert!(p.query(&policy, 37).is_err());
    for id in ["", "-1", "0", "1;drop", "9223372036854775808"] {
        p.snapshot_id = Some(id.into());
        assert!(p.query(&policy, 37).is_err());
    }
    p.dialect = Dialect::BigQuery;
    assert!(p.query(&policy, 37).is_err());
    p.snapshot_id = None;
    p.relation = "my-project.raw.orders".into();
    assert!(
        p.query(&policy, 37)
            .unwrap()
            .contains("FROM `my-project.raw.orders`")
    );
    assert!(p.query(&policy, u64::MAX).is_err());
    for bad in [
        "",
        "a.b.c.d",
        "a..b",
        "x\n",
        "t; SELECT 1",
        "t`",
        "t AS e",
        "a-b",
        &"a".repeat(64),
    ] {
        p.relation = bad.into();
        assert!(p.query(&policy, 0).is_err());
        assert!(p.decode(&policy, 0, &[0; 8]).is_err());
    }
    p.relation = "orders".into();
    p.tick_column = "a.b".into();
    assert!(p.query(&policy, 0).is_err());
    p.tick_column = "n".into();
    policy.layout.column = "c, 0".into();
    assert!(p.query(&policy, 0).is_err());
}

#[test]
fn checks_total_width_and_overflow() {
    let p = plan(Dialect::Postgres);
    let policy = policy(false);
    let row = [28, 1, 2, 3, 4, 5, 6, 7];
    let w = p.decode(&policy, 42, &row).unwrap();
    assert!(w.complete);
    assert_eq!(w.tick, 42);
    assert_eq!(w.counts.bins, [3, 4, 5, 6, 7]);
    assert_eq!((w.counts.nulls, w.counts.invalid), (1, 2));
    assert!(p.decode(&policy, 0, &row[..7]).is_err());
    assert!(p.decode(&policy, 0, &[0; 8]).is_ok());
    assert!(p.decode(&policy, 0, &[1; 8]).is_err());
    assert!(p.decode(&policy, 0, &[u64::MAX; 8]).is_err());
    assert!(plan(Dialect::MySql).decode(&policy, 42, &row).is_err());
}

#[test]
fn postgres_uses_grouping_only_for_one_wide_numeric_profile() {
    let p = plan(Dialect::Postgres);
    let mut numeric = policy(false);
    numeric.layout.cuts = (0..14).map(f64::from).collect();
    assert!(!p.query(&numeric, 0).unwrap().contains("width_bucket"));
    numeric.layout.cuts.push(14.);
    let grouped = p.query(&numeric, 0).unwrap();
    assert!(grouped.contains("pg_catalog.width_bucket"));
    assert!(grouped.contains("AS sk_bin_15"));
    assert!(
        !plan(Dialect::MySql)
            .query(&numeric, 0)
            .unwrap()
            .contains("width_bucket")
    );
    let mut categorical = policy(true);
    categorical.series = "location".into();
    assert!(
        !p.batch_query(&[numeric.clone(), categorical], 0)
            .unwrap()
            .contains("width_bucket")
    );
    numeric.layout.cuts = (0..997).map(f64::from).collect();
    assert!(p.query(&numeric, 0).is_err());
}

mod support;

mod live {
    use super::*;
    use support::Container;

    fn postgres_db(network: &str) -> Container {
        Container::postgres(network, "--pull=missing", " ", 500)
    }

    fn counts(line: &str) -> Vec<u64> {
        line.split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect()
    }

    fn run(dialect: Dialect, container: Container, ty: &str, extra: &str) {
        let mut refs: Value =
            serde_json::from_str(include_str!("../examples/wap/references.json")).unwrap();
        for side in ["child", "parent"] {
            refs[side]["dialect"] = json!(dialect);
        }
        let stmt = invoke("sql_references", refs).unwrap();
        let query = format!(
            "CREATE TEMPORARY TABLE orders(day_id BIGINT,id BIGINT);
            CREATE TEMPORARY TABLE payments(day_id BIGINT,order_id BIGINT);
            INSERT INTO orders VALUES (42,1),(42,2),(41,3);
            INSERT INTO payments VALUES (42,1),(42,1),(42,3),(42,3),(42,NULL);
            {};",
            stmt["sql"].as_str().unwrap()
        );
        assert_eq!(
            counts(&container.query(&query)),
            [5, 2, 1, 0, 0, 0, 1, 2, 0, 2]
        );
        let p = plan(dialect);
        let num = policy(false);
        let cat = policy(true);
        let mut batch = [num.clone(), cat.clone()];
        batch[0].series = "orders.price".into();
        let mut request = history(&p);
        let grouped = invoke("sql_history", request.clone()).unwrap();
        let other_ticks = (1..=48)
            .filter(|i| !matches!(i, 41 | 42))
            .map(|i| format!("({i},10)"))
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "CREATE TEMPORARY TABLE orders (window_id BIGINT, price {ty}, country VARCHAR(128));
            INSERT INTO orders VALUES
            (41,999,'UK'),(42,NULL,NULL),(42,-2,'UK'),(42,-1.5,'uk'),
            (42,-0.1,'UK '),(42,0,'È'),(42,0.2,'è'),(42,10,'O''Reilly'),(42,120,'DE');
            {};
            {};
            {};
            {extra}
            {};
            INSERT INTO orders (window_id, price) VALUES {other_ticks};
            {};",
            p.query(&cat, 42).unwrap(),
            p.query(&num, 43).unwrap(),
            p.batch_query(&batch, 42).unwrap(),
            p.query(&num, 42).unwrap(),
            grouped["sql"].as_str().unwrap()
        );
        let rows: Vec<_> = container.query(&sql).lines().map(counts).collect();
        assert_eq!(rows.len(), 4 + 48);
        request["rows"] = json!(&rows[4..]);
        request["complete"] = json!(true);
        request["plan_id"] = grouped["plan_id"].clone();
        let profiles = invoke("sql_history", request).unwrap();
        assert_eq!(profiles["history"][41]["bins"], json!(&rows[3][3..]));
        assert_eq!(rows[0], [8, 1, 0, 1, 1, 1, 1, 1, 2]);
        assert_eq!(rows[1], [0; 8]);
        let invalid = if extra.is_empty() { 0 } else { 3 };
        let windows = p.batch_decode(&batch, 42, &rows[2], true).unwrap();
        assert_eq!(windows[0].counts.bins, [1, 2, 1, 1, 2]);
        assert_eq!(windows[1].counts.bins, rows[0][3..]);
        assert_eq!(rows[3], [8 + invalid, 1, invalid, 1, 2, 1, 1, 2]);
        let window = p.decode(&cat, 42, &rows[0]).unwrap();
        assert_eq!(
            window.counts,
            cat.layout
                .profile(
                    "country,x\n,1\nUK,2\nuk,3\nUK ,4\nÈ,5\nè,6\nO'Reilly,7\nDE,8\n".as_bytes()
                )
                .unwrap()
        );
        let window = p.decode(&num, 42, &rows[3]).unwrap();
        let special = if extra.is_empty() {
            ""
        } else {
            "NaN,1\ninf,1\n-inf,1\n"
        };
        let csv = format!("price,x\n,1\n-2,2\n-1.5,3\n-0.1,4\n0,5\n0.2,6\n10,7\n120,8\n{special}");
        assert_eq!(window.counts, num.layout.profile(csv.as_bytes()).unwrap());

        if dialect == Dialect::Postgres {
            let mut wide = num;
            wide.layout.cuts.extend((11..40).map(f64::from));
            let stmt = format!("CREATE TEMPORARY TABLE orders (window_id BIGINT, price DOUBLE PRECISION, bucket BIGINT, n BIGINT);
                INSERT INTO orders (window_id,price) VALUES (41,999),(42,NULL),(42,-2),(42,-1.5),
                (42,-0.1),(42,0),(42,0.2),(42,10),(42,120),(42,'NaN'),(42,'inf'),(42,'-inf');
                {}; {};", p.query(&wide, 42).unwrap(), p.query(&wide, 43).unwrap());
            let results: Vec<_> = container.query(&stmt).lines().map(counts).collect();
            assert_eq!(results.len(), 2);
            assert_eq!(
                p.decode(&wide, 42, &results[0]).unwrap().counts,
                wide.layout.profile(csv.as_bytes()).unwrap()
            );
            assert_eq!(results[1], vec![0; wide.layout.cuts.len() + 4]);
        }
    }

    #[test]
    #[ignore = "starts a disposable PostgreSQL 17 container"]
    fn postgres_refinement() {
        let container = postgres_db("none");
        // No other session writes to this isolated fixture. Record both price
        // windows once and measure exactly those rows on both passes.
        container.query(
            "CREATE TABLE orders AS
            SELECT t AS window_id, CASE WHEN i < 9300 THEN (i * 10000 / 9300)
              WHEN t = 1 THEN 410 ELSE 485 END AS price
            FROM generate_series(1,2) AS t CROSS JOIN generate_series(0,9999) AS i",
        );
        let plan = plan(Dialect::Postgres);
        let mut policy = policy(false);
        policy.series = "price_cents".into();
        policy.layout.cuts = (1..100).map(|i| f64::from(i * 100)).collect();
        let collect = |policy: &Policy| {
            let one = |tick| {
                let sql = plan.query(policy, tick).unwrap();
                let row = counts(&container.query(&sql));
                plan.decode(policy, tick, &row).unwrap()
            };
            json!({"reference":one(1),"current":one(2)})
        };
        let mut request = json!({"original":collect(&policy),"threshold":0.05,"min_rows":500});
        let first = invoke("shape_check", request.clone()).unwrap();
        assert_eq!(first["original"]["status"], "unresolved");
        let interval = &first["original"]["inspect"];
        let extra = f64::midpoint(interval[0].as_f64().unwrap(), interval[1].as_f64().unwrap());
        assert_eq!(extra, 450.);
        let index = policy.layout.cuts.partition_point(|cut| *cut < extra);
        policy.layout.cuts.insert(index, extra);
        request["refined"] = collect(&policy);
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../examples/shape.json")).unwrap();
        let result = invoke("shape_check", request).unwrap();
        assert_eq!(result, invoke("shape_check", fixture).unwrap());
        assert_eq!(result["refined"]["status"], "at_or_above");
        assert_eq!(result["refined"]["evidence"]["shape"], 0.07);
    }

    #[test]
    #[ignore = "starts a disposable PostgreSQL 17 container"]
    fn postgres() {
        run(
            Dialect::Postgres,
            postgres_db("none"),
            "DOUBLE PRECISION",
            "INSERT INTO orders VALUES (42,'NaN',NULL),(42,'Infinity',NULL),(42,'-Infinity',NULL);",
        );
    }

    #[test]
    #[ignore = "starts a disposable MySQL 8.4 container"]
    fn mysql() {
        let db = Container::start(
            "none",
            &["-e", "MYSQL_ALLOW_EMPTY_PASSWORD=yes", "mysql:8.4"],
            vec![
                "mysql",
                "--default-character-set=utf8mb4",
                "-uroot",
                "-BN",
                "mysql",
                "-e",
            ],
        );
        db.wait_ready("SELECT 1 WHERE @@skip_networking = 0", 500);
        run(Dialect::MySql, db, "DOUBLE", "");
    }

    #[test]
    #[ignore = "starts Trino 484 plus an isolated PostgreSQL 17 Iceberg catalog"]
    fn iceberg() {
        let trino = Container::start(
            "none",
            &["-e", "CATALOG_MANAGEMENT=dynamic", "trinodb/trino:484"],
            vec!["trino", "--output-format", "TSV", "--execute"],
        );
        // The metadata DB shares only this disposable Trino container's loopback.
        let pg = postgres_db(&format!("container:{}", trino.id));
        pg.query(
          "CREATE TABLE iceberg_tables (catalog_name text, table_namespace text, table_name text,
           metadata_location text, previous_metadata_location text, iceberg_type text,
           PRIMARY KEY (catalog_name, table_namespace, table_name));
           CREATE TABLE iceberg_namespace_properties (catalog_name text, namespace text, property_key text,
           property_value text, PRIMARY KEY (catalog_name, namespace, property_key))");
        trino.wait_ready("SELECT 1", 500);
        let setup = trino.query(
            r#"
          CREATE CATALOG lake USING iceberg WITH (
             "iceberg.catalog.type"='jdbc',
             "iceberg.jdbc-catalog.catalog-name"='lake',
             "iceberg.jdbc-catalog.driver-class"='org.postgresql.Driver',
             "iceberg.jdbc-catalog.connection-url"='jdbc:postgresql://127.0.0.1:5432/postgres',
             "iceberg.jdbc-catalog.connection-user"='postgres',
             "iceberg.jdbc-catalog.default-warehouse-dir"='local:///warehouse',
             "fs.local.enabled"='true', "local.location"='/tmp');
          CREATE SCHEMA lake.raw;
          CREATE TABLE lake.raw.orders (window_id BIGINT, price DOUBLE, country VARCHAR);
          INSERT INTO lake.raw.orders VALUES (42,0.2,'UK'),(42,nan(),'uk'),(41,10,'UK');
          SELECT snapshot_id FROM lake.raw."orders$snapshots" ORDER BY committed_at DESC LIMIT 1;
        "#,
        );
        let mut p = plan(Dialect::Iceberg);
        p.relation = "lake.raw.orders".into();
        p.snapshot_id = Some(setup.lines().last().unwrap().into());
        let num = p.query(&policy(false), 42).unwrap();
        let cat = p.query(&policy(true), 42).unwrap();
        let grouped = invoke("sql_history", history(&p)).unwrap();
        let output = trino.query(&format!(
            "DELETE FROM lake.raw.orders WHERE country='uk'; {num}; {cat};
             {}; SELECT count(*) FROM lake.raw.orders WHERE window_id=42;",
            grouped["sql"].as_str().unwrap()
        ));
        let mut lines = output.lines().rev();
        assert_eq!(lines.next(), Some("1"));
        assert_eq!(lines.next(), Some("42\t2\t0\t1\t0\t0\t0\t1\t0"));
        assert_eq!(lines.next(), Some("41\t1\t0\t0\t0\t0\t0\t0\t1"));
        assert_eq!(lines.next(), Some("2\t0\t0\t1\t1\t0\t0\t0\t0"));
        assert_eq!(lines.next(), Some("2\t0\t1\t0\t0\t0\t1\t0"));
    }
}
