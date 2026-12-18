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

// Derive discovery and dispatch from the same input type for every transport.
macro_rules! operations {
    ($($name:literal: $input:ty => $description:literal),+ $(,)?) => {
        pub fn catalog() -> Vec<Operation> {
            vec![$(Operation {
                name: $name,
                description: $description,
                schema: json!(schemars::schema_for!($input)),
            }),+]
        }

        pub fn invoke(name: &str, args: Value) -> Result<Value> {
            ensure!(args.is_object(),"expected a JSON object");
            match name {
                $($name => {
                    let request: $input = serde_json::from_value(args)?;
                    Ok(serde_json::to_value(request.run()?)?)
                },)+
                _ => bail!("unknown operation"),
            }
        }
    };
}

operations! {
    "learn": crate::learn::Learn =>
        "Learn seasonal thresholds from trusted count history and a budget, then challenge the frozen choice on later windows. Shadow use only. Check status and blockers.",
    "shadow": crate::learn::Shadow =>
        "Score subsequent windows with a learned policy and its exact frozen reference. Read only. Include every tick after reference.through_tick.",
    "shadow_trial": crate::learn::Trial =>
        "Compare two frozen policies on identical reviewed windows. Inspect newly missed incidents, timing, interruptions and cost. No automatic policy changes or delivery.",
    "release_observation": crate::observation::ReleaseObservation =>
        "Check a single-output audit against scheduled and visible release identities. Return one routing observation. No publication, writes or messages.",
    "quiet_audit": crate::quiet::QuietAudit =>
        "Sample quiet ticks to audit misses. Include unscored_sample_size to sample missing scores separately and review every flag. Fixed timeline only. No approval or future guarantee.",
    "route_backtest": crate::attention::Backtest =>
        "Compare interruption costs and missed pages. Use holdout to test the earlier winner on later closes. Incomplete labels prevent selection.",
    "dbt_review": crate::dbt::Review =>
        "Review small inline dbt Core PostgreSQL build artifacts against an independent model, test list and invocation ID. No files or database connections. Prefer dbt-check for private artifacts.",
    "shape_check": crate::shape::ShapeCheck =>
        "Bound the numeric empirical distribution gap at all possible thresholds. Optionally verify a recount using finer cuts. Diagnostic only.",
    "alert_preview": crate::alerts::Preview =>
        "Simulate owner, page and recovery messages for one audited publication schedule. No messages are sent.",
    "check_snapshots": crate::snapshots::CheckSnapshots =>
        "Compare local snapshot receipts for source, replica and restore at one declared transaction boundary. Verify collectors independently. A pass only covers the supplied projections.",
    "audit_release": crate::wap::Release =>
        "Evaluate one Write Audit Publish release with a trusted manifest, per-output audits and cross-table checks. Does not move the catalog pointer.",
    "recheck_release": crate::wap::RecheckRelease =>
        "Replay a release against a retained receipt, current publisher manifest and approved cross-output limits. Callers must authenticate the inputs independently. The publisher must enforce the checks atomically.",
    "investigate_release": crate::investigation::Investigation =>
        "Replay an exact release, expose shared inputs behind checks and show unaffected outputs alongside warnings. Declared lineage only. Never grants publication authority.",
    "audit": crate::wap::Audit =>
        "Evaluate a private Write Audit Publish candidate against a required contract and trusted history. Return pass, hold or reject with evidence. Never publishes.",
    "recheck": crate::wap::Recheck =>
        "Recompute a WAP audit against current publisher identity. Advisory eligibility only. The trusted publisher must enforce the conditions atomically.",
    "mix": crate::mix::Mix =>
        "Decompose a rate change into shifts within groups, changes in group shares and unresolved contributions. Use mutually exclusive groups and complete totals.",
    "drift_panel": crate::panel::DriftPanel =>
        "Check aligned anomaly scores against matching clean history. One advisory review for an isolated spike or a broader change. Inspect support before interpreting a quiet result.",
    "pca_fit": crate::pca::PcaFit =>
        "Learn a frozen principal component model from trusted named measurements. Check calibration, holdout evidence and support. Shadow use only.",
    "pca_score": crate::pca::PcaScore =>
        "Score later measurement vectors against a frozen PCA model. Set compact=true for counts and recent runs, or omit it for all contributions. Advisory only.",
    "embedding_fit": crate::embedding::EmbeddingFit =>
        "Fit a fixed projection layout and reference summary on trusted embeddings. Sensitive input. Prefer local JSONL for large or private data.",
    "embedding_profile": crate::embedding::EmbeddingProfile =>
        "Summarize embedding vectors on a frozen layout or combine disjoint, identified shards. Small summaries may reveal sensitive information.",
    "embedding_compare": crate::embedding::EmbeddingCompare =>
        "Compare embedding summaries on one frozen layout. Inspect zero vectors, magnitudes, concentration and projected direction changes. Advisory only.",
    "relationships": crate::relationships::Relationships =>
        "Discover exact arithmetic, ordering, null and category relationships in trusted rows. Use mapping_directions to constrain ambiguous key directions. Validate on later history. Advisory only.",
    "joint": crate::joint::Joint =>
        "Compare aligned two-field count tables for changes in association, even when each field's distribution is unchanged. Descriptive evidence only.",
    "gradual": crate::gradual::Gradual =>
        "Accumulate small, sustained changes relative to seasonal references. Returns review evidence only. Calibrate on representative replay data.",
    "describe": Describe =>
        "Inspect an inline numeric reference CSV. Return exact sample quantiles, missingness and a suggested layout. Use approved data only.",
    "profile": Profile =>
        "Build one complete histogram from inline CSV. Prefer source-side SQL for sensitive data.",
    "compare": Compare =>
        "Compare two complete, compatible profiles. Reports changes only, without judging harm.",
    "replay": Replay =>
        "Replay a chronological series against frozen seasonal references. No notifications are sent.",
    "sql_references": crate::sql::reconcile::References =>
        "Plan a read-only foreign key check or decode its counts. Multiple children may reference one parent. Verify both snapshots and finality independently.",
    "sql_reconcile": crate::sql::reconcile::Reconcile =>
        "Compare a draft against an independent same-tick reference by key. Generate read-only SQL or validate its aggregate counts. Never queries the database. Incomplete or invalid reference results omit the required check.",
    "sql_batch": Batch =>
        "Generate one aggregate statement for several series on the same relation and tick. Optionally validate a returned count vector in policy order.",
    "sql_history": crate::sql::HistoryPlan =>
        "Generate a grouped query for consecutive ticks without a policy. Decode complete ordered results for learn. No database execution.",
    "sql_plan": Query =>
        "Generate read-only aggregate SQL for a single tick. Does not execute a query.",
    "decode": Decode =>
        "Validate aggregate counts from a SQL plan and attach externally verified completeness.",
    "calibrate": Calibration =>
        "Rank policies against labeled incidents and explicit costs. Unlabeled ticks count as clean. Evaluate the chosen policy on separate data.",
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

impl Describe {
    fn run(self) -> Result<Value> {
        crate::describe(self.csv.as_bytes(), &self.column)
    }
}

impl Profile {
    fn run(self) -> Result<Window> {
        self.policy.validate()?;
        let counts = self.policy.layout.profile(self.csv.as_bytes())?;
        Ok(window(self.policy, self.tick, counts))
    }
}

impl Compare {
    fn run(self) -> Result<crate::Evidence> {
        let Self {
            policy,
            reference,
            current,
        } = self;
        policy.validate()?;
        for w in [&reference, &current] {
            ensure!(
                w.complete && w.series == policy.series && w.layout == policy.layout,
                "incomplete or incompatible profile"
            );
        }
        compare(&policy.layout, &reference.counts, 1, &current.counts)
    }
}

#[derive(serde::Serialize)]
struct ReplayResult {
    decisions: Vec<crate::Decision>,
}

impl Replay {
    fn run(self) -> Result<ReplayResult> {
        let Self { policy, windows } = self;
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
        Ok(ReplayResult { decisions })
    }
}

impl Batch {
    fn run(self) -> Result<Value> {
        let Self {
            plan,
            policies,
            tick,
            row,
            complete,
            plan_id,
        } = self;
        let sql = plan.batch_query(&policies, tick)?;
        let id = crate::wap::digest((&sql, &policies))?;
        match (row, complete, plan_id) {
            (None, None, None) => Ok(json!({"sql": sql, "plan_id": id})),
            (Some(row), Some(complete), Some(original)) => {
                ensure!(original == id, "SQL batch plan or policy order changed");
                Ok(json!({"windows": plan.batch_decode(&policies, tick, &row, complete)?}))
            }
            _ => bail!("supply row, complete and plan_id together"),
        }
    }
}

impl Query {
    fn run(self) -> Result<Value> {
        self.policy.validate()?;
        Ok(json!({"sql": self.plan.query(&self.policy, self.tick)?}))
    }
}

impl Decode {
    fn run(self) -> Result<Window> {
        self.policy.validate()?;
        let mut window = self.plan.decode(&self.policy, self.tick, &self.row)?;
        window.complete = self.complete;
        Ok(window)
    }
}
