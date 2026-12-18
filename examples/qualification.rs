//! Timed local PostgreSQL pilot. Never connects to an existing database.
//! Run with --live for one draft per 30 s for four hours. Logs to stdout.
use anyhow::{Context, Result, ensure};
use serde_json::json;
use sketchy::{
    Policy,
    operations::invoke,
    sql::{Dialect, Plan},
};
use std::{
    process::Command,
    thread::sleep,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

struct Pg(String);
fn run(args: &[&str]) -> Result<String> {
    let out = Command::new("docker").args(args).output()?;
    ensure!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(String::from_utf8(out.stdout)?.trim().to_owned())
}
impl Pg {
    fn sql(&self, q: &str) -> Result<String> {
        run(&[
            "exec",
            &self.0,
            "psql",
            "-U",
            "postgres",
            "-XAtq",
            "-v",
            "ON_ERROR_STOP=1",
            "-c",
            q,
        ])
    }
    fn start() -> Result<Self> {
        let pg = Self(run(&[
            "run",
            "--rm",
            "-d",
            "--network",
            "none",
            "-e",
            "POSTGRES_HOST_AUTH_METHOD=trust",
            "postgres:17",
        ])?);
        for _ in 0..80 {
            if pg
                .sql("SELECT 1 WHERE current_setting('listen_addresses') <> ''")
                .as_deref()
                .ok()
                == Some("1")
            {
                return Ok(pg);
            }
            sleep(Duration::from_millis(500));
        }
        anyhow::bail!("PostgreSQL failed to start")
    }
}
impl Drop for Pg {
    fn drop(&mut self) {
        let _ = run(&["rm", "-f", &self.0]);
    }
}
fn now() -> Result<u64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
}

fn main() -> Result<()> {
    let live = std::env::args().any(|v| v == "--live");
    let count = if std::env::args().any(|v| v == "--smoke") {
        24
    } else {
        480
    };
    let pg = Pg::start()?;
    let start = Instant::now();
    let p: Policy = serde_json::from_value(json!({
        "series":"orders.price", "layout":{"column":"price_cents","cuts":(1..32).map(|n|n*100).collect::<Vec<_>>()},
        "train":2,"period":1,"min_rows":500,"open_after":2,"close_after":2,
        "rules":[{"signal":"shape","action":"review","threshold":0.05}]
    }))?;
    let plan = Plan {
        dialect: Dialect::Postgres,
        relation: "draft".into(),
        tick_column: "window_id".into(),
        snapshot_id: None,
    };
    let mut timeline = vec![];
    let mut events = 0;
    let mut last = 0;
    for tick in 1..=count {
        let scheduled = if live {
            Duration::from_secs(30 * tick)
        } else {
            Duration::ZERO
        };
        sleep(scheduled.saturating_sub(start.elapsed()));
        let lag = start.elapsed().saturating_sub(scheduled);
        let measure = Instant::now();
        let phase = (tick - 1) % 24;
        let cycle = (tick - 1) / 24;
        let failure = match phase {
            1 | 2 => "promotion",
            4 => "missing_manifest",
            6 => "swap",
            9 => "unit",
            12..=16 => "source_late",
            18 => "confounded",
            20 => "small_unit",
            21 => "missing_ledger",
            _ => "ordinary",
        };
        let revised = match failure {
            "swap" => "CASE id WHEN 1 THEN 1900 WHEN 2 THEN 100 ELSE cents END",
            "promotion" => "cents / 2",
            "unit" => "CASE WHEN id % 5=0 THEN cents * 100 ELSE cents END",
            "small_unit" => "CASE WHEN id = 9 THEN cents * 100 ELSE cents END",
            "confounded" => "CASE WHEN id = 9 THEN cents * 100 ELSE cents / 2 END",
            _ => "cents",
        };
        let expected = if matches!(failure, "promotion" | "confounded") {
            "cents / 2"
        } else {
            "cents"
        };
        let rows = 10000 + cycle * 41;
        let q = plan.query(&p, tick)?;
        let sql=format!("BEGIN; SET LOCAL statement_timeout='10s';
           CREATE TEMP TABLE ledger AS SELECT id,CASE id WHEN 1 THEN 100 WHEN 2 THEN 1900 ELSE 50+((id*79+{cycle}*13)%3000) END AS cents FROM generate_series(1,{rows}) id;
           CREATE TEMP TABLE draft AS SELECT id,{tick} AS window_id,cents AS price_cents FROM ledger;
           {q}; UPDATE draft d SET price_cents={revised} FROM (SELECT id AS k,cents FROM ledger) l WHERE d.id=l.k;
           {q}; SELECT count(*) FROM draft JOIN ledger USING(id) WHERE price_cents IS DISTINCT FROM {expected}; ROLLBACK;");
        let raw = pg.sql(&sql)?;
        let lines: Vec<_> = raw.lines().collect();
        ensure!(lines.len() == 3);
        let decode = |line: &str| -> Result<_> {
            let row = line
                .split('|')
                .map(str::parse)
                .collect::<Result<Vec<u64>, _>>()?;
            plan.decode(&p, tick, &row)
        };
        let reference = decode(lines[0])?;
        let candidate = decode(lines[1])?;
        let errors = lines[2].parse::<u64>()?;
        ensure!((errors > 0) == matches!(failure, "swap" | "unit" | "small_unit" | "confounded"));
        let mut a = reference.clone();
        let mut b = a.clone();
        a.tick = 0;
        b.tick = 1;
        // The same trusted control is repeated twice to isolate collection and
        // decision behavior. No claim about training on independent history.
        let mut current = candidate.clone();
        current.tick = 2;
        current.complete = !matches!(failure, "missing_manifest" | "source_late");
        let checks = if failure == "missing_ledger" {
            json!({})
        } else {
            json!({"ledger":errors})
        };
        let args = json!({
            "revision":{"dataset":"orders","scope":"pilot","base_revision":"control","base_generation":0,"candidate_revision":format!("draft-{tick}"),"candidate_digest":format!("synthetic-{tick}")},
            "tick":2,"contract":{"mode":"append","fields":[{"policy":p,"max_nulls":0,"max_invalid":0,"hold_on_review":false}],"limits":{"ledger":0}},
            "profiles":{"orders.price":{"history":[a,b],"candidate":current}},"checks":checks,"expected_rows":rows
        });
        let result = invoke("audit", args)?;
        let verdict = result["verdict"].as_str().context("missing verdict")?;
        let expected = if errors > 0 {
            "reject"
        } else if matches!(
            failure,
            "missing_manifest" | "missing_ledger" | "source_late"
        ) {
            "hold"
        } else {
            "pass"
        };
        ensure!(verdict == expected, "{tick} unexpected verdict {verdict}");
        let warning = !result["warnings"].as_array().unwrap().is_empty();
        let shape = result["fields"]["orders.price"]["seasonal"]["evidence"]["shape"].as_f64();
        if failure == "swap" {
            ensure!(reference.counts == candidate.counts)
        }
        if verdict == "pass" {
            last = tick
        }
        // Model an orchestrator with a successful downstream receipt on pass.
        timeline.push(json!({"tick":tick,"verdict":verdict,"published":verdict=="pass","incident":false,"impact_confirmed":false,"reason":failure}));
        let routing = invoke(
            "alert_preview",
            json!({"dataset":"orders","owner":"demo","last_good_tick":0,
            "warn_after_ticks":2,"page_after_ticks":4,"observations":timeline}),
        )?;
        let history = routing["events"].as_array().unwrap();
        ensure!(history.len() >= events && history.len() <= events + 1);
        let action = history.get(events).map(|v| v["route"].clone());
        events = history.len();
        println!(
            "{}",
            json!({"tick":tick,"live":live,"unix":now()?,"elapsed_ms":start.elapsed().as_millis(),"lag_ms":lag.as_millis(),"work_ms":measure.elapsed().as_millis(),"rows":rows,"case":failure,"errors":errors,"shape":shape,"warning":warning,"verdict":verdict,"action":action,"stale":tick-last})
        );
    }
    Ok(())
}
