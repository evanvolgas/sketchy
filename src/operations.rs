//! One schema and one implementation per operation, shared across transports.
use crate::{Counts, Monitor, Policy, Window, calibration::Calibration, compare, sql::Plan};
use anyhow::{Result, bail, ensure};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Describe {
    column: String,
    csv: String,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Profile {
    policy: Policy,
    tick: u64,
    /// Inline UTF-8 CSV with a header and the configured column. Empty fields are null.
    csv: String,
}
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Compare {
    policy: Policy,
    reference: Window,
    current: Window,
}
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Replay {
    policy: Policy,
    windows: Vec<Window>,
}
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Query {
    policy: Policy,
    plan: Plan,
    tick: u64,
}
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Batch {
    plan: Plan,
    policies: Vec<Policy>,
    tick: u64,
    /// Supply both row and complete to validate the ordered result.
    row: Option<Vec<u64>>,
    complete: Option<bool>,
    /// Echo the identifier that accompanied the generated SQL, preserving policy order.
    plan_id: Option<String>,
}
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Decode {
    policy: Policy,
    plan: Plan,
    tick: u64,
    /// True only with independent confirmation that this scheduled window is final.
    complete: bool,
    /// Total, nulls, invalid, then each bin in order.
    row: Vec<u64>,
}
pub struct Operation {
    pub name: &'static str,
    pub description: &'static str,
    pub schema: Value,
}
pub fn catalog() -> Vec<Operation> {
    macro_rules! op {
        ($name:literal,$description:literal,$args:ty) => {
            Operation {
                name: $name,
                description: $description,
                schema: json!(schemars::schema_for!($args)),
            }
        };
    }
    vec![
        op!(
            "release_observation",
            "Check a single-output audit against scheduled and visible release identities. Return one routing observation. No publication, writes or messages.",
            crate::observation::ReleaseObservation
        ),
        op!(
            "route_backtest",
            "Compare interruption costs and missed pages on a labeled publication timeline. Incomplete labels prevent policy selection.",
            crate::attention::Backtest
        ),
        op!(
            "dbt_review",
            "Review small inline dbt Core PostgreSQL build artifacts against an independent model, test list and invocation ID. No files or database connections. Prefer dbt-check for private artifacts.",
            crate::dbt::Review
        ),
        op!(
            "shape_check",
            "Bound the numeric empirical distribution gap at all possible thresholds. Optionally verify a recount using finer cuts. Diagnostic only.",
            crate::shape::ShapeCheck
        ),
        op!(
            "alert_preview",
            "Simulate owner, page and recovery messages for one audited publication schedule. No messages are sent.",
            crate::alerts::Preview
        ),
        op!(
            "audit_release",
            "Evaluate one Write Audit Publish release with a trusted manifest, per-output audits and cross-table checks. Does not move the catalog pointer.",
            crate::wap::Release
        ),
        op!(
            "audit",
            "Evaluate a private Write Audit Publish candidate against a required contract and trusted history. Return pass, hold or reject with evidence. Never publishes.",
            crate::wap::Audit
        ),
        op!(
            "recheck",
            "Recompute a WAP audit against current publisher identity. Advisory eligibility only. The trusted publisher must enforce the conditions atomically.",
            crate::wap::Recheck
        ),
        op!(
            "mix",
            "Decompose a rate change into shifts within groups, changes in group shares and unresolved contributions. Use mutually exclusive groups and complete totals.",
            crate::mix::Mix
        ),
        op!(
            "joint",
            "Compare aligned two-field count tables for changes in association, even when each field's distribution is unchanged. Descriptive evidence only.",
            crate::joint::Joint
        ),
        op!(
            "gradual",
            "Accumulate small, sustained changes relative to seasonal references. Returns review evidence only. Calibrate on representative replay data.",
            crate::gradual::Gradual
        ),
        op!(
            "describe",
            "Inspect an inline numeric reference CSV. Return exact sample quantiles, missingness and a suggested layout. Use approved data only.",
            Describe
        ),
        op!(
            "profile",
            "Build one complete histogram from inline CSV. Prefer source-side SQL for sensitive data.",
            Profile
        ),
        op!(
            "compare",
            "Compare two complete, compatible profiles. Reports changes only, without judging harm.",
            Compare
        ),
        op!(
            "replay",
            "Replay a chronological series against frozen seasonal references. No notifications are sent.",
            Replay
        ),
        op!(
            "sql_batch",
            "Generate one aggregate statement for several series on the same relation and tick. Optionally validate a returned count vector in policy order.",
            Batch
        ),
        op!(
            "sql_plan",
            "Generate read-only aggregate SQL for a single tick. Does not execute a query.",
            Query
        ),
        op!(
            "decode",
            "Validate aggregate counts from a SQL plan and attach externally verified completeness.",
            Decode
        ),
        op!(
            "calibrate",
            "Rank policies against labeled incidents and explicit costs. Unlabeled ticks count as clean. Evaluate the chosen policy on separate data.",
            Calibration
        ),
    ]
}

pub fn window(policy: Policy, tick: u64, counts: Counts) -> Window {
    Window {
        series: policy.series,
        layout: policy.layout,
        tick,
        complete: true,
        counts,
    }
}

pub fn invoke(name: &str, args: Value) -> Result<Value> {
    match name {
        "release_observation" => Ok(json!(
            serde_json::from_value::<crate::observation::ReleaseObservation>(args)?.run()?
        )),
        "route_backtest" => serde_json::from_value::<crate::attention::Backtest>(args)?.run(),
        "dbt_review" => Ok(json!(
            serde_json::from_value::<crate::dbt::Review>(args)?.run()?
        )),
        "shape_check" => Ok(json!(
            serde_json::from_value::<crate::shape::ShapeCheck>(args)?.run()?
        )),
        "alert_preview" => Ok(json!(
            serde_json::from_value::<crate::alerts::Preview>(args)?.run()?
        )),
        "audit_release" => serde_json::from_value::<crate::wap::Release>(args)?.run(),
        "audit" => Ok(json!(
            serde_json::from_value::<crate::wap::Audit>(args)?.run()?
        )),
        "recheck" => serde_json::from_value::<crate::wap::Recheck>(args)?.run(),
        "mix" => Ok(json!(
            serde_json::from_value::<crate::mix::Mix>(args)?.run()?
        )),
        "joint" => Ok(json!(
            serde_json::from_value::<crate::joint::Joint>(args)?.run()?
        )),
        "gradual" => Ok(json!(
            serde_json::from_value::<crate::gradual::Gradual>(args)?.run()?
        )),
        "describe" => {
            let Describe { column, csv } = serde_json::from_value(args)?;
            crate::describe(csv.as_bytes(), &column)
        }
        "profile" => {
            let Profile { policy, tick, csv } = serde_json::from_value(args)?;
            policy.validate()?;
            let counts = policy.layout.profile(csv.as_bytes())?;
            Ok(json!(window(policy, tick, counts)))
        }
        "compare" => {
            let Compare {
                policy,
                reference,
                current,
            } = serde_json::from_value(args)?;
            policy.validate()?;
            for w in [&reference, &current] {
                ensure!(
                    w.complete && w.series == policy.series && w.layout == policy.layout,
                    "incomplete or incompatible profile"
                );
            }
            Ok(json!(compare(
                &policy.layout,
                &reference.counts,
                1,
                &current.counts
            )?))
        }
        "replay" => {
            let Replay { policy, windows } = serde_json::from_value(args)?;
            ensure!(
                !windows.is_empty()
                    && windows.len() <= 2048
                    && windows.len() * policy.layout.width() <= 100_000,
                "replay size outside limits"
            );
            let mut monitor = Monitor::new(policy)?;
            let decisions = windows
                .into_iter()
                .map(|w| monitor.observe(w))
                .collect::<Result<Vec<_>>>()?;
            Ok(json!({"decisions": decisions}))
        }
        "sql_batch" => {
            let Batch {
                plan,
                policies,
                tick,
                row,
                complete,
                plan_id,
            } = serde_json::from_value(args)?;
            use sha2::{Digest, Sha256};
            let sql = plan.batch_query(&policies, tick)?;
            use std::fmt::Write;
            let mut id = String::with_capacity(64);
            for byte in Sha256::digest(serde_json::to_vec(&(&sql, &policies))?) {
                write!(&mut id, "{byte:02x}")?;
            }
            match (row, complete, plan_id) {
                (None, None, None) => Ok(json!({"sql":sql,"plan_id":id})),
                (Some(row), Some(complete), Some(original)) => {
                    ensure!(original == id, "SQL batch plan or policy order changed");
                    Ok(json!({"windows":plan.batch_decode(&policies,tick,&row,complete)?}))
                }
                _ => bail!("supply row, complete and plan_id together"),
            }
        }
        "sql_plan" => {
            let Query { policy, plan, tick } = serde_json::from_value(args)?;
            policy.validate()?;
            Ok(json!({"sql":plan.query(&policy,tick)?}))
        }
        "decode" => {
            let Decode {
                policy,
                plan,
                tick,
                complete,
                row,
            } = serde_json::from_value(args)?;
            policy.validate()?;
            let mut w = plan.decode(&policy, tick, &row)?;
            w.complete = complete;
            Ok(json!(w))
        }
        "calibrate" => Ok(json!(serde_json::from_value::<Calibration>(args)?.run()?)),
        _ => bail!("unknown operation"),
    }
}
