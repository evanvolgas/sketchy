//! Offline bridge. The caller executes the SELECT and attests to source identity.
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sketchy::{
    Policy, Window,
    sql::{Dialect, Plan},
    wap::{Audit, Contract, EvidenceSet, Field, Mode, Revision},
};
use std::{collections::BTreeMap, fmt::Write as _, io, io::Read};

const USAGE: &str =
    "sketchy-snowflake-shadow plan|audit|request clean|swapped|unverified|FILE.json";
const CHECKS: [&str; 5] = [
    "LEDGER_ROWS",
    "BAD_LEDGER_KEYS",
    "BAD_DRAFT_KEYS",
    "DISAGREEMENTS",
    "OUTSIDE_SCOPE",
];
const PROFILE: [&str; 6] = [
    "SK_TOTAL",
    "SK_NULLS",
    "SK_INVALID",
    "SK_BIN_0",
    "SK_BIN_1",
    "SK_BIN_2",
];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    revision: Revision,
    tick: u64,
    expected_rows: u64,
    published_rows: u64,
    history_rows: [u64; 2],
    verified: bool,
    history: String,
    published: String,
    candidate: String,
    ledger: String,
}

struct Job {
    config: Config,
    policy: Policy,
    sql: String,
    id: String,
    headers: Vec<String>,
    demo: bool,
}

fn quoted(name: &str) -> Result<String> {
    let parts = name.split('.').collect::<Vec<_>>();
    ensure!(
        parts.len() == 3
            && parts.iter().all(|part| {
                part.starts_with(|c: char| c.is_ascii_uppercase())
                    && part.len() <= 63
                    && part
                        .bytes()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
            }),
        "use uppercase DATABASE.SCHEMA.OBJECT identifiers"
    );
    Ok(format!("\"{}\"", parts.join("\".\"")))
}

impl Job {
    fn load(name: &str) -> Result<Self> {
        let mut fixture = String::new();
        let config = match name {
            "clean" | "swapped" | "unverified" => {
                let amount = if name == "swapped" {
                    "CASE ORDER_ID WHEN 1 THEN 2000 WHEN 9 THEN 100 ELSE AMOUNT_CENTS END"
                } else {
                    "AMOUNT_CENTS"
                };
                fixture = include_str!("fixture.sql").replace("{amount}", amount);
                Config {
                    revision: Revision {
                        dataset: "demo_orders".into(),
                        scope: "day=42".into(),
                        base_revision: "demo-v1".into(),
                        base_generation: 1,
                        candidate_revision: format!("demo-{name}"),
                        candidate_digest: format!("mock-{name}"),
                    },
                    tick: 42,
                    expected_rows: 10,
                    published_rows: 10,
                    history_rows: [10, 10],
                    verified: name != "unverified",
                    history: "SK_HISTORY".into(),
                    published: "SK_BASE".into(),
                    candidate: "SK_DRAFT".into(),
                    ledger: "SK_LEDGER".into(),
                }
            }
            path => serde_json::from_reader(std::fs::File::open(path)?)?,
        };
        Self::build(config, fixture)
    }

    fn build(config: Config, fixture: String) -> Result<Self> {
        let demo = !fixture.is_empty();
        let c = &config;
        let tick = c.tick;
        ensure!(
            tick >= 2 && c.expected_rows > 0,
            "require two previous ticks and a nonempty source manifest"
        );
        let mut names = std::collections::HashSet::new();
        for relation in [&c.history, &c.published, &c.candidate, &c.ledger] {
            ensure!(names.insert(relation), "use four distinct relations");
            if !demo {
                quoted(relation)?;
            }
        }
        let policy: Policy = serde_json::from_str(include_str!("policy.json"))?;
        let mut body = format!("WITH\n{fixture}");
        let mut columns = Vec::new();
        let mut headers = vec!["SK_PLAN_ID".to_string()];
        for (alias, relation, t) in [
            ("H1", &c.history, tick - 2),
            ("H2", &c.history, tick - 1),
            ("BASE", &c.published, tick),
            ("DRAFT", &c.candidate, tick),
        ] {
            let sql = plan(relation).query(&policy, t)?;
            writeln!(body, "{alias} AS (\n{sql}\n),")?;
            for key in PROFILE {
                let label = format!("{alias}_{key}");
                columns.push(format!("{alias}.{key} AS {label}"));
                headers.push(label);
            }
        }
        body += &format!(
            include_str!("controls.sql"),
            candidate = if demo {
                c.candidate.clone()
            } else {
                quoted(&c.candidate)?
            },
            ledger = if demo {
                c.ledger.clone()
            } else {
                quoted(&c.ledger)?
            },
            tick = tick
        );
        headers.extend(CHECKS.map(String::from));
        columns.extend(CHECKS.map(String::from));
        let suffix = format!(
            " AS SK_PLAN_ID,\n  {}\nFROM H1 CROSS JOIN H2 CROSS JOIN BASE CROSS JOIN DRAFT\nCROSS JOIN SK_RECONCILIATION CROSS JOIN SK_SCOPE",
            columns.join(",\n  ")
        );
        let mut id = String::from("sk_");
        for byte in Sha256::digest(serde_json::to_vec(&(
            "shadow-v1",
            &config,
            &policy,
            &body,
            &suffix,
        ))?) {
            write!(id, "{byte:02x}")?;
        }
        let sql = format!("{body}SELECT '{id}'{suffix}");
        Ok(Self {
            config,
            policy,
            sql,
            id,
            headers,
            demo,
        })
    }

    fn read(&self, input: impl Read) -> Result<Audit> {
        let mut buf = Vec::new();
        input.take(8193).read_to_end(&mut buf)?;
        ensure!(buf.len() <= 8192, "oversize summary");
        let mut reader = csv::Reader::from_reader(buf.as_slice());
        ensure!(
            reader
                .headers()?
                .iter()
                .eq(self.headers.iter().map(String::as_str)),
            "expected exact ordered CSV headers"
        );
        let mut records = reader.records();
        let record = records.next().context("empty summary")??;
        ensure!(
            records.next().is_none() && record.get(0) == Some(&self.id),
            "expected one row for this plan"
        );
        let counts = record
            .iter()
            .skip(1)
            .map(|x| {
                ensure!(
                    x.bytes().all(|b| b.is_ascii_digit()),
                    "expected unsigned integer counts"
                );
                let count = x.parse::<u64>()?;
                ensure!(count <= (1 << 53), "count exceeds exact range");
                Ok(count)
            })
            .collect::<Result<Vec<_>>>()?;
        let c = &self.config;
        let p = &self.policy;
        let decode = |name: &str, t, i: usize, rows: Option<u64>| -> Result<Window> {
            let row = &counts[i * PROFILE.len()..(i + 1) * PROFILE.len()];
            let mut window = plan(name).decode(p, t, row)?;
            window.complete = c.verified && rows.is_none_or(|n| n == row[0]);
            Ok(window)
        };
        let evidence = EvidenceSet {
            history: vec![
                decode(&c.history, c.tick - 2, 0, Some(c.history_rows[0]))?,
                decode(&c.history, c.tick - 1, 1, Some(c.history_rows[1]))?,
            ],
            published: Some(decode(&c.published, c.tick, 2, Some(c.published_rows))?),
            candidate: decode(&c.candidate, c.tick, 3, None)?,
        };
        let [ledger_rows, bad_ledger, bad_draft, disagreements, outside] =
            counts[4 * PROFILE.len()..]
        else {
            bail!("invalid check layout")
        };
        let limits = BTreeMap::from([
            ("invalid_draft_keys".into(), 0),
            ("outside_scope".into(), 0),
            ("ledger_reconciliation".into(), 0),
        ]);
        let mut checks = BTreeMap::new();
        if c.verified {
            checks.insert("invalid_draft_keys".into(), bad_draft);
            checks.insert("outside_scope".into(), outside);
            if ledger_rows == c.expected_rows && bad_ledger == 0 {
                checks.insert("ledger_reconciliation".into(), disagreements);
            }
        }
        Ok(Audit {
            reconciliation: None,
            revision: c.revision.clone(),
            tick: c.tick,
            expected_rows: c.expected_rows,
            expected_partitions: None,
            partition_rows: None,
            checks,
            contract: Contract {
                mode: Mode::Replace,
                limits,
                fields: vec![Field {
                    policy: p.clone(),
                    max_nulls: 0,
                    max_invalid: 0,
                    hold_on_review: false,
                    max_replacement_shape: Some(0.25),
                }],
            },
            profiles: BTreeMap::from([(p.series.clone(), evidence)]),
        })
    }
}

fn plan(name: &str) -> Plan {
    Plan {
        dialect: Dialect::Snowflake,
        relation: name.into(),
        tick_column: "WINDOW_ID".into(),
        snapshot_id: None,
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(args.len() == 3, USAGE);
    let job = Job::load(&args[2])?;
    match args[1].as_str() {
        "plan" => println!("{}", job.sql),
        "audit" | "request" => {
            let audit = job.read(io::stdin().lock())?;
            let outcome = audit.run()?;
            let output = if args[1] == "request" {
                serde_json::to_value(audit)?
            } else {
                serde_json::json!({"shadow_only":true,"synthetic":job.demo,"plan_id":job.id,"receipt":outcome})
            };
            println!("{}", serde_json::to_string(&output)?);
        }
        _ => bail!(USAGE),
    }
    Ok(())
}

#[cfg(test)]
mod tests;
