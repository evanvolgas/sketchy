//! Disposable end-to-end PostgreSQL audit and guarded publication.
//! See research/publication.md. Requires Docker and a local postgres:17 image.
use serde_json::{Value, json};
use sketchy::{
    Policy, Window,
    sql::{Dialect, Plan},
    wap::Audit,
};
use std::{
    io::Write,
    process::{Command, Output, Stdio},
    thread,
    time::Duration,
};

struct Pg(String);

impl Drop for Pg {
    fn drop(&mut self) {
        let _ = Command::new("docker").args(["rm", "-f", &self.0]).output();
    }
}

fn checked(out: Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap().trim().to_owned()
}

impl Pg {
    fn start() -> Self {
        let db = Self(checked(
            Command::new("docker")
                .args([
                    "run",
                    "--rm",
                    "--pull=never",
                    "-d",
                    "--network",
                    "none",
                    "-e",
                    "POSTGRES_HOST_AUTH_METHOD=trust",
                    "postgres:17",
                ])
                .output()
                .unwrap(),
        ));
        for _ in 0..120 {
            let out = db.exec("SELECT 1 WHERE current_setting('listen_addresses') <> ''");
            if out.status.success() && checked(out) == "1" {
                return db;
            }
            thread::sleep(Duration::from_millis(250));
        }
        panic!("disposable PostgreSQL did not start");
    }

    fn exec(&self, sql: &str) -> Output {
        Command::new("docker")
            .args([
                "exec",
                &self.0,
                "psql",
                "-U",
                "postgres",
                "-XqAt",
                "-v",
                "ON_ERROR_STOP=1",
                "-c",
                sql,
            ])
            .output()
            .unwrap()
    }

    fn sql(&self, sql: &str) -> String {
        checked(self.exec(sql))
    }

    fn install(&self, policy_digest: &str) {
        // Reuse the actual publication function, excluding all demo data and fake audits.
        let (ddl, _) = include_str!("../examples/wap/postgres.sql")
            .split_once("-- Write.")
            .unwrap();
        self.sql(ddl);
        self.sql(&format!(r#"
            CREATE ROLE reader;
            CREATE ROLE auditor;
            CREATE ROLE publisher;
            REVOKE CREATE ON SCHEMA public FROM PUBLIC;
            ALTER FUNCTION publish(text,text,text,text) SECURITY DEFINER;
            ALTER FUNCTION publish(text,text,text,text) SET search_path=pg_catalog,public,pg_temp;
            REVOKE ALL ON FUNCTION publish(text,text,text,text) FROM PUBLIC;
            GRANT EXECUTE ON FUNCTION publish(text,text,text,text) TO publisher;
            GRANT SELECT ON published TO reader;
            GRANT INSERT ON audits TO auditor;

            CREATE TABLE ledger(id int PRIMARY KEY, price int NOT NULL);
            INSERT INTO ledger SELECT i,CASE WHEN i<=750 THEN 2 WHEN i<=990 THEN 20 ELSE 120 END
              FROM generate_series(1,1000) AS i;

            -- A revision is an immutable byte string with an ordered list of items.
            INSERT INTO revisions
            SELECT 'orders','day=2026-12-17',version,
                   convert_to(jsonb_agg(jsonb_build_object('id',id,'price',
                     CASE WHEN version='old' THEN price-1
                          WHEN version='swapped' AND id=1 THEN 120
                          WHEN version='swapped' AND id=1000 THEN 2
                          ELSE price END) ORDER BY id)::text,'UTF8')
            FROM ledger CROSS JOIN (VALUES ('old'),('swapped'),('pending'),('wrong_hash'),('good'),('rival')) AS v(version)
            GROUP BY version;
            INSERT INTO heads VALUES ('orders','day=2026-12-17','old',8,decode('{policy_digest}','hex'));
            CREATE VIEW staged AS
              SELECT r.revision,x.*,42 AS tick FROM revisions r
              CROSS JOIN LATERAL jsonb_to_recordset(convert_from(r.payload,'UTF8')::jsonb)
                AS x(id int,price int);
            CREATE TABLE history AS
              SELECT tick,id,price-1 AS price FROM ledger CROSS JOIN (VALUES(40),(41)) AS t(tick);
            GRANT SELECT ON ledger,history,heads,revisions,staged TO auditor;
        "#));
        for name in ["old", "swapped", "pending", "wrong_hash", "good", "rival"] {
            self.sql(&format!(
                "CREATE VIEW {name} AS SELECT * FROM staged WHERE revision='{name}';
                               GRANT SELECT ON {name} TO auditor"
            ));
        }
    }

    fn profile(&self, policy: &Policy, relation: &str, tick: u64) -> Window {
        let plan = Plan {
            dialect: Dialect::Postgres,
            relation: relation.into(),
            tick_column: "tick".into(),
            snapshot_id: None,
        };
        let row = self.sql(&format!(
            "SET ROLE auditor; {}",
            plan.query(policy, tick).unwrap()
        ));
        let values = row
            .split('|')
            .map(|n| n.parse().unwrap())
            .collect::<Vec<_>>();
        plan.decode(policy, tick, &values).unwrap()
    }

    fn visible(&self) -> String {
        self.sql("SET ROLE reader; SELECT revision,generation,payload::jsonb->0->>'price' FROM published")
    }

    fn audit(&self, template: &Audit, name: &str, expected: &str) -> Value {
        // Only hard-coded fixture aliases are used in this test.
        let mut input = serde_json::to_value(template).unwrap();
        let policy = &template.contract.fields[0].policy;
        // Simulate a badly routed digest returned by an upstream worker.
        let digest_source = if name == "wrong_hash" {
            "swapped"
        } else {
            name
        };
        let digest = self.sql(&format!(
            "SET ROLE auditor; SELECT encode(sha256(payload),'hex')
                            FROM revisions WHERE revision='{digest_source}'"
        ));
        input["revision"]["candidate_revision"] = json!(name);
        input["revision"]["candidate_digest"] = json!(digest);
        input["profiles"]["price_usd.v1"]["candidate"] = json!(self.profile(policy, name, 42));
        let controls = self.sql(&format!("SET ROLE auditor;
              SELECT json_build_object('duplicate_keys',(SELECT count(*)-count(DISTINCT id) FROM {name}),
                'unit_mismatches',count(*) FILTER (WHERE l.price IS DISTINCT FROM s.price))
              FROM ledger l FULL JOIN {name} s USING(id)"));
        let mut checks: Value = serde_json::from_str(&controls).unwrap();
        if name == "pending" {
            checks.as_object_mut().unwrap().remove("unit_mismatches");
        }
        input["checks"] = checks;

        // Execute the same gate the pipeline would call. Denied receipts are
        // recorded too so the test can exercise a second check by the publisher.
        let mut gate = Command::new(env!("CARGO_BIN_EXE_sketchy"))
            .arg("gate")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        gate.stdin
            .take()
            .unwrap()
            .write_all(input.to_string().as_bytes())
            .unwrap();
        let out = gate.wait_with_output().unwrap();
        let receipt: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(out.status.success(), expected == "pass");
        assert_eq!(receipt["verdict"], expected);
        let audit: Audit = serde_json::from_value(input).unwrap();
        assert_eq!(receipt, json!(audit.run().unwrap()));

        // The auditor role supplies the receipt. The unprivileged publisher
        // receives just a revision name and audit ID.
        let literal = receipt.to_string().replace('\'', "''");
        self.sql(&format!("SET ROLE auditor; INSERT INTO audits
            SELECT r->>'audit_id',i->>'dataset',i->>'scope',i->>'base_revision',
                   (i->>'base_generation')::bigint,i->>'candidate_revision',
                   decode(i->>'candidate_digest','hex'),decode(i->>'policy_digest','hex'),r->>'verdict'
            FROM (SELECT r,r->'identity' AS i FROM (VALUES ('{literal}'::jsonb)) AS v(r)) AS verified"));
        receipt
    }

    fn publish(&self, name: &str, receipt: &Value) -> String {
        let id = receipt["audit_id"].as_str().unwrap();
        assert!(id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()));
        self.sql(&format!(
            "BEGIN; SET LOCAL ROLE publisher;
            SELECT publish('orders','day=2026-12-17','{name}','{id}'); COMMIT"
        ))
    }
}

#[test]
#[ignore = "requires Docker with local postgres:17"]
fn gated_postgres_publication() {
    let db = Pg::start();
    let mut template: Audit =
        serde_json::from_str(include_str!("../examples/wap/audit.json")).unwrap();
    db.install(&template.contract.digest().unwrap());
    let policy = &template.contract.fields[0].policy;
    let field = template.profiles.get_mut(&policy.series).unwrap();
    field.history = (40..=41)
        .map(|t| db.profile(policy, "history", t))
        .collect();
    field.published = Some(db.profile(policy, "old", 42));
    template.expected_rows = db
        .sql("SET ROLE auditor; SELECT count(*) FROM ledger")
        .parse()
        .unwrap();
    let head = db.sql("SET ROLE auditor; SELECT revision,generation FROM heads");
    let (base, generation) = head.split_once('|').unwrap();
    template.revision.base_revision = base.into();
    template.revision.base_generation = generation.parse().unwrap();
    assert!(
        !db.exec("SET ROLE reader; SELECT * FROM staged")
            .status
            .success()
    );
    assert!(
        !db.exec("SET ROLE publisher; UPDATE heads SET revision='swapped'")
            .status
            .success()
    );
    assert_eq!(db.visible(), "old|8|1");

    let bad = db.audit(&template, "swapped", "reject");
    let pending = db.audit(&template, "pending", "hold");
    let wrong_hash = db.audit(&template, "wrong_hash", "pass");
    let good = db.audit(&template, "good", "pass");
    let rival = db.audit(&template, "rival", "pass");
    assert_eq!(bad["fields"], good["fields"]);
    assert_eq!(
        bad["violations"],
        json!(["unit_mismatches has 2 violations, limit 0"])
    );
    assert_eq!(db.publish("swapped", &bad), "held");
    assert_eq!(db.publish("pending", &pending), "held");
    assert_eq!(db.publish("wrong_hash", &wrong_hash), "held");
    assert_eq!(db.publish("swapped", &good), "held");
    // Simulate an administrator changing the approved policy after the audit.
    db.sql("UPDATE heads SET policy_digest=sha256('new policy')");
    assert_eq!(db.publish("good", &good), "held");
    db.sql(&format!(
        "UPDATE heads SET policy_digest=decode('{}','hex')",
        template.contract.digest().unwrap()
    ));
    assert_eq!(db.visible(), "old|8|1");

    assert_eq!(db.publish("good", &good), "applied");
    assert_eq!(db.visible(), "good|9|2");
    assert_eq!(db.publish("rival", &rival), "held");
    assert_eq!(db.publish("good", &good), "already_applied");
    assert_eq!(db.visible(), "good|9|2");
    assert_eq!(db.sql("SELECT count(*) FROM receipts"), "1");
}
