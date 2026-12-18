//! Counterfactual release decisions on public UCI invoice lines. Only
//! synthetic line numbers and prices enter a disposable local database.
use anyhow::{Context, Result, ensure};
use calamine::{DataType, Reader, Xlsx, open_workbook};
use serde_json::json;
use sketchy::pg::Job;
use std::{collections::BTreeMap, process::Command, time::Duration};
use tokio_postgres::{Client, NoTls};

#[derive(Default)]
struct Day {
    prices: Vec<i64>,
    affected: Vec<bool>,
}
fn load(path: &str) -> Result<BTreeMap<i32, Day>> {
    let mut workbook: Xlsx<_> = open_workbook(path)?;
    let tab = workbook.worksheet_range("Online Retail")?;
    ensure!(tab.get_size() == (541910, 8), "unexpected workbook");
    let mut days = BTreeMap::<i32, Day>::new();
    for row in tab.rows().skip(1) {
        let date = row[4].get_datetime().context("date")?.as_f64() as i32 - 40513;
        if !(1..373).contains(&date) {
            continue;
        }
        let v = row[5].as_f64().context("price")? * 1_000_000.;
        ensure!(
            (v - v.round()).abs() < 0.0001 && v.abs() < 9e13,
            "unexpected price"
        );
        let x = v.round() as i64;
        ensure!(x <= 0 || x % 5 == 0, "discount would require rounding");
        let selected = row[0]
            .to_string()
            .bytes()
            .fold(0xcbf29ce484222325u64, |h, b| {
                (h ^ b as u64).wrapping_mul(0x100000001b3)
            })
            % 100
            < 2;
        let d = days.entry(date).or_default();
        d.prices.push(x);
        d.affected.push(selected);
    }
    ensure!(
        days.range(243..).count() == 111
            && days
                .range(243..)
                .map(|(_, d)| d.prices.len())
                .sum::<usize>()
                == 254856,
        "incorrect evaluation days"
    );
    Ok(days)
}

struct Database(String);
impl Drop for Database {
    fn drop(&mut self) {
        let _ = Command::new("docker").args(["rm", "-f", &self.0]).output();
    }
}
fn password() -> Result<String> {
    let out = Command::new("openssl")
        .args(["rand", "-hex", "24"])
        .output()?;
    let secret = String::from_utf8(out.stdout)?.trim().to_owned();
    ensure!(
        out.status.success() && secret.len() == 48 && secret.bytes().all(|b| b.is_ascii_hexdigit()),
        "temporary password generation failed"
    );
    Ok(secret)
}
async fn setup() -> Result<(Database, Client, String)> {
    let secret = password()?;
    let audit = password()?;
    let out = Command::new("docker")
        .args([
            "run",
            "--rm",
            "-d",
            "-p",
            "127.0.0.1::5432",
            "-e",
            "POSTGRES_PASSWORD",
            "postgres@sha256:97fb53376be3e4fb1a8a61421daa69dcc3bf2fa39bda3259f5245f9a455af1a9",
        ])
        .env("POSTGRES_PASSWORD", &secret)
        .output()?;
    ensure!(out.status.success(), "could not start PostgreSQL");
    let db = Database(String::from_utf8(out.stdout)?.trim().into());
    let out = Command::new("docker")
        .args(["port", &db.0, "5432/tcp"])
        .output()?;
    let port = String::from_utf8(out.stdout)?
        .trim()
        .strip_prefix("127.0.0.1:")
        .context("loopback only")?
        .parse::<u16>()?;
    let base = format!("host=127.0.0.1 port={port} dbname=postgres sslmode=disable");
    for _ in 0..80 {
        if let Ok((c, conn)) =
            tokio_postgres::connect(&format!("{base} user=postgres password={secret}"), NoTls).await
        {
            tokio::spawn(async move {
                let _ = conn.await;
            });
            c.batch_execute(&format!(
                "CREATE ROLE collector LOGIN PASSWORD '{audit}';
             ALTER ROLE collector SET default_transaction_read_only=on;
             CREATE SCHEMA pilot;
             CREATE TABLE pilot.history(t int,k bigint,x bigint);
             CREATE INDEX ON pilot.history(t);
             CREATE TABLE pilot.draft(LIKE pilot.history);
             CREATE TABLE pilot.ledger(LIKE pilot.history,sketchy_version bigint);
             CREATE TABLE pilot.closes(ledger text, tick bigint,version bigint,closed bool,expected_rows bigint);
             GRANT USAGE ON SCHEMA pilot TO collector;
             GRANT SELECT ON ALL TABLES IN SCHEMA pilot TO collector;"
            ))
            .await?;
            return Ok((db, c, format!("{base} user=collector password={audit}")));
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    anyhow::bail!("database startup timeout")
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .context("expected path to Online Retail.xlsx")?;
    let guarded = std::env::args().any(|x| x == "--guarded");
    let days = load(&path)?;
    let (_db, admin, dsn) = setup().await?;
    let mut refs = Vec::new();
    let mut eligible = 0;
    for (index, (date, day)) in days.iter().enumerate() {
        let t = index as i32 + 1;
        let raw = &day.prices;
        if *date >= 243 {
            let history = &refs[refs.len() - 7..];
            let scaled: Vec<_> = raw
                .iter()
                .zip(&day.affected)
                .map(|(&p, &yes)| if yes { p * 100 } else { p })
                .collect();
            let sale: Vec<_> = raw
                .iter()
                .map(|&p| if p > 0 { p / 5 * 4 } else { p })
                .collect();
            let mut swapped = raw.clone();
            let j = raw
                .iter()
                .position(|p| *p != raw[0])
                .context("need unequal prices")?;
            swapped.swap(0, j);
            eligible += usize::from(&scaled != raw);
            for (name, candidate, ledger) in [
                ("original", raw, raw),
                ("unit", &scaled, raw),
                ("unit_shared", &scaled, &scaled),
                ("discount", &sale, &sale),
                ("discount_stale", &sale, raw),
                ("swap", &swapped, raw),
                ("swap_shared", &swapped, &swapped),
            ] {
                admin
                    .batch_execute("TRUNCATE pilot.draft,pilot.ledger,pilot.closes")
                    .await?;
                admin.execute("INSERT INTO pilot.draft SELECT $1,k,x FROM unnest($2::bigint[]) WITH ORDINALITY AS p(x,k)",&[&t,candidate]).await?;
                let stale = name == "discount_stale";
                let revision = if stale { 1_i64 } else { 2_i64 };
                admin.execute("INSERT INTO pilot.ledger SELECT $1,k,x,$3 FROM unnest($2::bigint[]) WITH ORDINALITY AS p(x,k)",&[&t,ledger,&revision]).await?;
                admin
                    .execute(
                        "INSERT INTO pilot.closes VALUES ('pilot.ledger',$1,$2,true,$3)",
                        &[&i64::from(t), &revision, &(ledger.len() as i64)],
                    )
                    .await?;
                let control = guarded.then(|| json!({"manifest":"pilot.closes","version":2}));
                let job: Job = serde_json::from_value(json!({
                  "database":"postgres","role":"collector","dataset":"retail","scope":"sales",
                  "base_revision":format!("day-{}",t-1),"base_generation":t-1,
                  "candidate_revision":format!("day-{t}-{name}"),"tick":t,"complete":true,
                  "expected_rows":raw.len(),"training":history,"ledger":"pilot.ledger","history":"pilot.history",
                  "ledger_guard":control,"candidate":"pilot.draft","key_column":"k","tick_column":"t",
                  "contract":{"mode":"append","limits":{"duplicate_keys":0,"unit_mismatches":0},
                    "fields":[{"policy":{"series":"prices","layout":{"column":"x","cuts":[0,1000000,2000000,5000000,10000000,25000000,100000000]},
                      "min_rows":200,"period":1,"train":7,"open_after":1,"close_after":1,
                      "rules":[{"signal":"shape","threshold":0.10,"action":"review"},{"signal":"tail","threshold":0.01,"action":"incident"}]},
                      "max_nulls":0,"max_invalid":0,"hold_on_review":false}]}
                }))?;
                let receipt = job.run(&dsn, None).await?;
                let dif = &receipt["collection"]["differences"];
                let changed = raw.iter().zip(candidate).filter(|(a, b)| a != b).count();
                let errors = ledger.iter().zip(candidate).filter(|(a, b)| a != b).count();
                let absolute: i128 = ledger
                    .iter()
                    .zip(candidate)
                    .map(|(&a, &b)| (i128::from(b) - i128::from(a)).abs())
                    .sum();
                let pending = receipt["collection"]["ledger_status"]["reason"].is_string();
                let measured = &receipt["collection"]["checks"]["unit_mismatches"];
                ensure!(
                    dif["wrong_values"] == errors
                        && dif["absolute_change"] == absolute.to_string()
                        && pending == (guarded && stale)
                        && if pending {
                            measured.is_null() && receipt["verdict"] == "hold"
                        } else {
                            measured == errors && (receipt["verdict"] == "reject") == (errors > 0)
                        },
                    "wrong reconciliation at day {date}"
                );
                let field = &receipt["fields"]["prices"]["seasonal"];
                println!(
                    "{}",
                    json!({"day":date,"case":name,"rows":raw.len(),"changed":changed,
                    "pending":pending,"errors":errors,"verdict":receipt["verdict"],"review":!receipt["warnings"].as_array().unwrap().is_empty(),
                    "shape":field["evidence"]["shape"],"tail":field["evidence"]["tail"],"incident":field["incident"]})
                );
            }
        }
        admin.execute("INSERT INTO pilot.history SELECT $1,k,x FROM unnest($2::bigint[]) WITH ORDINALITY AS p(x,k)",&[&t,raw]).await?;
        refs.push(json!({"tick":t,"expected_rows":raw.len()}));
    }
    ensure!(eligible == 97, "unexpected cohort membership");
    Ok(())
}
