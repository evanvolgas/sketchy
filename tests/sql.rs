use serde_json::json;
use sketchy::Policy;
use sketchy::sql::{Dialect, Plan};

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

// Disposable local containers. No host ports, mounts or user database credentials.
mod live {
    use super::*;
    use std::process::{Command, Output};
    struct Container(String);

    impl Drop for Container {
        fn drop(&mut self) {
            let _ = Command::new("docker").args(["rm", "-f", &self.0]).output();
        }
    }

    fn checked(output: Output) -> String {
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    }

    fn start(image: &str, env: &str, network: &str) -> Container {
        let id = checked(
            Command::new("docker")
                .args(["run", "--rm", "-d", "--network", network, "-e", env, image])
                .output()
                .unwrap(),
        );
        Container(id.trim().into())
    }

    fn execute(container: &Container, client: &[&str], sql: &str) -> Output {
        Command::new("docker")
            .args(["exec", &container.0])
            .args(client)
            .arg(sql)
            .output()
            .unwrap()
    }

    fn wait_ready(container: &Container, client: &[&str], ready: &str) {
        assert!(
            (0..120).any(|_| {
                let out = execute(container, client, ready);
                if out.status.success() && out.stdout == b"1\n" {
                    return true;
                }
                std::thread::sleep(std::time::Duration::from_millis(500));
                false
            }),
            "database startup timed out"
        );
    }

    const PG_CLIENT: &[&str] = &[
        "psql",
        "-U",
        "postgres",
        "-XAtq",
        "-F",
        " ",
        "-v",
        "ON_ERROR_STOP=1",
        "-c",
    ];
    const PG_READY: &str = "SELECT 1 WHERE current_setting('listen_addresses') <> ''";

    fn run(dialect: Dialect, image: &str, env: &str, client: &[&str], ty: &str, extra: &str) {
        let container = start(image, env, "none");
        let ready = match dialect {
            Dialect::Postgres => PG_READY,
            _ => "SELECT 1 WHERE @@skip_networking = 0",
        };
        wait_ready(&container, client, ready);
        let p = plan(dialect);
        let num = policy(false);
        let cat = policy(true);
        let mut batch = [num.clone(), cat.clone()];
        batch[0].series = "orders.price".into();
        let sql = format!(
            "CREATE TEMPORARY TABLE orders (window_id BIGINT, price {ty}, country VARCHAR(128));
            INSERT INTO orders VALUES
            (41,999,'UK'),(42,NULL,NULL),(42,-2,'UK'),(42,-1.5,'uk'),
            (42,-0.1,'UK '),(42,0,'È'),(42,0.2,'è'),(42,10,'O''Reilly'),(42,120,'DE');
            {};
            {};
            {};
            {extra}
            {};",
            p.query(&cat, 42).unwrap(),
            p.query(&num, 43).unwrap(),
            p.batch_query(&batch, 42).unwrap(),
            p.query(&num, 42).unwrap()
        );
        let output = checked(execute(&container, client, &sql));
        let rows: Vec<Vec<u64>> = output
            .lines()
            .map(|line| {
                line.split_whitespace()
                    .map(|s| s.parse().unwrap())
                    .collect()
            })
            .collect();
        assert_eq!(rows.len(), 4);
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
            let output = checked(execute(&container, client, &stmt));
            let results = output
                .lines()
                .map(|line| {
                    line.split_whitespace()
                        .map(|s| s.parse::<u64>().unwrap())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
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
        use sketchy::operations::invoke;
        let container = start("postgres:17", "POSTGRES_HOST_AUTH_METHOD=trust", "none");
        wait_ready(&container, PG_CLIENT, PG_READY);
        // No other session writes to this isolated fixture. Record both price
        // windows once and measure exactly those rows on both passes.
        checked(execute(
            &container,
            PG_CLIENT,
            "CREATE TABLE orders AS
            SELECT t AS window_id, CASE WHEN i < 9300 THEN (i * 10000 / 9300)
              WHEN t = 1 THEN 410 ELSE 485 END AS price
            FROM generate_series(1,2) AS t CROSS JOIN generate_series(0,9999) AS i",
        ));
        let plan = plan(Dialect::Postgres);
        let mut policy = policy(false);
        policy.series = "price_cents".into();
        policy.layout.cuts = (1..100).map(|i| f64::from(i * 100)).collect();
        let collect = |policy: &Policy| {
            let one = |tick| {
                let sql = plan.query(policy, tick).unwrap();
                let row = checked(execute(&container, PG_CLIENT, &sql))
                    .split_whitespace()
                    .map(|s| s.parse().unwrap())
                    .collect::<Vec<u64>>();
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
            "postgres:17",
            "POSTGRES_HOST_AUTH_METHOD=trust",
            PG_CLIENT,
            "DOUBLE PRECISION",
            "INSERT INTO orders VALUES (42,'NaN',NULL),(42,'Infinity',NULL),(42,'-Infinity',NULL);",
        );
    }

    #[test]
    #[ignore = "starts a disposable MySQL 8.4 container"]
    fn mysql() {
        run(
            Dialect::MySql,
            "mysql:8.4",
            "MYSQL_ALLOW_EMPTY_PASSWORD=yes",
            &[
                "mysql",
                "--default-character-set=utf8mb4",
                "-uroot",
                "-BN",
                "mysql",
                "-e",
            ],
            "DOUBLE",
            "",
        );
    }

    #[test]
    #[ignore = "starts Trino 484 plus an isolated PostgreSQL 17 Iceberg catalog"]
    fn iceberg() {
        let trino = start("trinodb/trino:484", "CATALOG_MANAGEMENT=dynamic", "none");
        // The metadata DB shares only this disposable Trino container's loopback.
        let pg = start(
            "postgres:17",
            "POSTGRES_HOST_AUTH_METHOD=trust",
            &format!("container:{}", trino.0),
        );
        wait_ready(&pg, PG_CLIENT, PG_READY);
        checked(execute(&pg,PG_CLIENT,
          "CREATE TABLE iceberg_tables (catalog_name text, table_namespace text, table_name text,
           metadata_location text, previous_metadata_location text, iceberg_type text,
           PRIMARY KEY (catalog_name, table_namespace, table_name));
           CREATE TABLE iceberg_namespace_properties (catalog_name text, namespace text, property_key text,
           property_value text, PRIMARY KEY (catalog_name, namespace, property_key))"));
        let cli = &["trino", "--output-format", "TSV", "--execute"];
        wait_ready(&trino, cli, "SELECT 1");
        let query = |sql: &str| checked(execute(&trino, cli, sql));
        let setup = query(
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
        let output = query(&format!(
            "DELETE FROM lake.raw.orders WHERE country='uk'; {num}; {cat};
             SELECT count(*) FROM lake.raw.orders WHERE window_id=42;"
        ));
        let mut lines = output.lines().rev();
        assert_eq!(lines.next(), Some("1"));
        assert_eq!(lines.next(), Some("2\t0\t0\t1\t1\t0\t0\t0\t0"));
        assert_eq!(lines.next(), Some("2\t0\t1\t0\t0\t0\t1\t0"));
    }
}
