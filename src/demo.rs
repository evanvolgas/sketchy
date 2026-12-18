//! Offline, deterministic walk-through. Uses a reduced copy of real synthetic
//! dbt artifacts plus a fresh in-memory audit of reconstructed order lines.
use crate::{dbt, operations::invoke};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::fmt::Write;

pub fn demo() -> Result<Value> {
    let review: dbt::Review = serde_json::from_str(include_str!("../examples/demo/build.json"))?;
    let report = review.run()?;
    ensure!(report.verdict == "pass", "unexpected demo artifact status");
    let job: Value = serde_json::from_str(include_str!("../integrations/pilot/orders.json"))?;
    let policy = &job["contract"]["fields"][0]["policy"];
    let prices: Vec<_> = (0..1000).map(|i| 100 * (i % 100 + 1)).collect();
    let window = |tick: u64, values: &[usize]| -> Result<Value> {
        let mut csv = String::from("price_cents\n");
        for v in values {
            writeln!(&mut csv, "{v}")?;
        }
        invoke("profile", json!({"csv":csv,"policy":policy,"tick":tick}))
    };
    let audit = |values: &[usize]| -> Result<Value> {
        let errors = prices.iter().zip(values).filter(|(a, b)| a != b).count();
        let net: i64 = prices
            .iter()
            .zip(values)
            .map(|(&a, &b)| b as i64 - a as i64)
            .sum();
        let absolute: usize = prices
            .iter()
            .zip(values)
            .map(|(&a, &b)| a.abs_diff(b))
            .sum();
        let candidate = window(42, values)?;
        let spec = json!({
            "revision":{"dataset":"orders","scope":"demo","base_revision":"visible_41","base_generation":1,
              "candidate_revision":"offline-simulation","candidate_digest":crate::wap::digest(values)?},
            "tick":42,"expected_rows":prices.len(),"contract":job["contract"],
            "checks":{"unit_mismatches":errors,"duplicate_keys":0,"dbt_build":0},
            "profiles":{"orders.price_cents.v1":{"history":[window(40,&prices)?,window(41,&prices)?],"candidate":candidate}}
        });
        let result = invoke("audit", spec)?;
        Ok(
            json!({"ledger_errors":errors,"verdict":result["verdict"],"violations":result["violations"],
            "net_cents":net,"absolute_cents":absolute,
            "shape":result["fields"]["orders.price_cents.v1"]["seasonal"]["evidence"]["shape"]}),
        )
    };
    let mut changed = prices.clone();
    changed.swap(0, 1);
    let wrong = audit(&changed)?;
    let corrected = audit(&prices)?;
    Ok(
        json!({"simulation":true,"rows":prices.len(),"dbt_build":report.verdict,
        "required_tests":report.checks.len(),"after_price_swap":wrong,"corrected":corrected,"published":false}),
    )
}
