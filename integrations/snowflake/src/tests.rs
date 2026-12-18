use super::*;
use sqlparser::{ast::Statement, dialect::SnowflakeDialect, parser::Parser};

fn sealed() -> Config {
    serde_json::from_str(include_str!("../sealed.example.json")).unwrap()
}

const CLEAN: &str = include_str!("../mock/clean.csv");
const SWAPPED: &str = include_str!("../mock/swapped.csv");
const UNVERIFIED: &str = include_str!("../mock/unverified.csv");

#[test]
fn every_plan_is_a_single_snowflake_query() -> Result<()> {
    for job in [
        Job::load("clean")?,
        Job::load("swapped")?,
        Job::load("unverified")?,
        Job::build(sealed(), String::new())?,
    ] {
        assert!(matches!(
            Parser::parse_sql(&SnowflakeDialect {}, &job.sql)?.as_slice(),
            [Statement::Query(_)]
        ));
    }
    Ok(())
}

#[test]
fn prices_are_swapped_but_the_histogram_is_unchanged() -> Result<()> {
    let mut profiles = vec![];
    for (name, input, verdict) in [
        ("clean", CLEAN, "pass"),
        ("swapped", SWAPPED, "reject"),
        ("unverified", UNVERIFIED, "hold"),
    ] {
        let audit = Job::load(name)?.read(input.as_bytes())?;
        let receipt = audit.run()?;
        assert_eq!(receipt.verdict, verdict);
        profiles.push(audit.profiles["order_cents.v1"].candidate.counts.clone());
        if name == "swapped" {
            assert_eq!(audit.checks["ledger_reconciliation"], 2);
        }
    }
    assert!(profiles.windows(2).all(|p| p[0] == p[1]));
    Ok(())
}

#[test]
fn invalid_layout_scope_and_accidental_reuse_fail() -> Result<()> {
    let job = Job::load("clean")?;
    for csv in [
        String::new(),
        SWAPPED.to_owned(),
        format!("{CLEAN}{CLEAN}"),
        CLEAN.replace("SK_TOTAL", "SK_NULLS"),
        CLEAN.replacen(",10,0", ",9,0", 1),
        CLEAN.replacen(",10,0", ",10,-1", 1),
        "0".repeat(8193),
    ] {
        assert!(job.read(csv.as_bytes()).is_err());
    }
    for invalid in [
        "ORDERS",
        "lab.frozen.orders",
        "LAB.FROZEN.ORDER_BASE",
        "LAB.FROZEN.X;DELETE",
    ] {
        let mut config = sealed();
        config.candidate = invalid.into();
        assert!(Job::build(config, String::new()).is_err());
    }
    let mut config = sealed();
    let before = Job::build(sealed(), String::new())?;
    config.revision.base_generation += 1;
    let after = Job::build(config, String::new())?;
    assert_ne!(before.id, after.id);
    Ok(())
}

#[test]
fn no_pass_for_stale_or_invalid_controls() -> Result<()> {
    let job = Job::load("clean")?;
    for (controls, expected) in [
        ("9,0,0,1,0", "hold"),
        ("10,1,0,1,0", "hold"),
        ("10,0,1,0,0", "reject"),
        ("10,0,0,0,1", "reject"),
    ] {
        let mock = CLEAN.replace(",10,0,0,0,0\n", &format!(",{controls}\n"));
        assert_eq!(job.read(mock.as_bytes())?.run()?.verdict, expected);
    }
    let mut config = sealed();
    config.verified = true;
    config.history_rows = [10, 11];
    config.published_rows = 10;
    config.expected_rows = 10;
    let real = Job::build(config, String::new())?;
    let fabricated = CLEAN.replace(&job.id, &real.id);
    assert_eq!(real.read(fabricated.as_bytes())?.run()?.verdict, "hold");
    Ok(())
}

#[test]
#[ignore = "executes SELECTs in a local DuckDB CLI, not Snowflake"]
fn execute_fixtures() -> Result<()> {
    for (name, mock) in [
        ("clean", CLEAN),
        ("swapped", SWAPPED),
        ("unverified", UNVERIFIED),
    ] {
        let job = Job::load(name)?;
        assert_eq!(duckdb(&job.sql)?.trim(), mock.trim());
    }
    Ok(())
}

fn duckdb(sql: &str) -> Result<String> {
    let result = std::process::Command::new("duckdb")
        .args([
            "-init",
            "/dev/null",
            "-csv",
            "-header",
            ":memory:",
            "-c",
            sql,
        ])
        .output()?;
    ensure!(
        result.status.success(),
        "DuckDB failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(String::from_utf8(result.stdout)?)
}

#[test]
#[ignore = "executes the sealed-input plan on in-memory DuckDB tables"]
fn execute_sealed_plan() -> Result<()> {
    let mut config = sealed();
    config.verified = true;
    config.history_rows = [10, 10];
    config.published_rows = 10;
    config.expected_rows = 10;
    let job = Job::build(config, String::new())?;
    let setup = "ATTACH ':memory:' AS LAB;
        CREATE SCHEMA LAB.FROZEN;
        CREATE TABLE LAB.FROZEN.ORDER_BASE AS
            SELECT 42 AS WINDOW_ID, i AS ORDER_ID, i * 100 AS AMOUNT_CENTS FROM range(1, 11) t(i);
        CREATE TABLE LAB.FROZEN.ORDER_HISTORY AS
            SELECT t AS WINDOW_ID, ORDER_ID, AMOUNT_CENTS FROM LAB.FROZEN.ORDER_BASE CROSS JOIN range(40,42) h(t);
        CREATE TABLE LAB.FROZEN.ORDER_DRAFT AS FROM LAB.FROZEN.ORDER_BASE;
        CREATE TABLE LAB.FROZEN.ORDER_LEDGER AS FROM LAB.FROZEN.ORDER_BASE;";
    for (mutation, expected) in [
        ("", "pass"),
        (
            "UPDATE LAB.FROZEN.ORDER_LEDGER SET ORDER_ID=1 WHERE ORDER_ID=2;",
            "hold",
        ),
        (
            "UPDATE LAB.FROZEN.ORDER_DRAFT SET ORDER_ID=1 WHERE ORDER_ID=2;",
            "reject",
        ),
        (
            "INSERT INTO LAB.FROZEN.ORDER_DRAFT VALUES (43,11,100);",
            "reject",
        ),
        (
            "UPDATE LAB.FROZEN.ORDER_DRAFT SET AMOUNT_CENTS=201 WHERE ORDER_ID=2;",
            "reject",
        ),
        (
            "UPDATE LAB.FROZEN.ORDER_DRAFT SET AMOUNT_CENTS=NULL WHERE ORDER_ID=2;",
            "reject",
        ),
    ] {
        let csv = duckdb(&format!("{setup}{mutation}{}", job.sql))?;
        assert_eq!(
            job.read(csv.as_bytes())?.run()?.verdict,
            expected,
            "{mutation}"
        );
    }
    Ok(())
}
