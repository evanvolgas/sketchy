//! Verify a dbt Core build against an independent list of expected tests.
//! An artifact review does not authorize publication or certify table contents.
use crate::arguments::Arguments;
use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Read,
    path::Path,
};

#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    pub model: String,
    pub tests: Vec<String>,
    pub database: String,
    pub schema: String,
    pub alias: String,
    /// From the orchestrator's independently captured dbt invocation event.
    pub invocation_id: Option<String>,
    /// Optional SHA-256 pins for every required compiled statement, by unique ID.
    #[serde(default)]
    pub compiled_sha256: BTreeMap<String, String>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Review {
    pub policy: Contract,
    pub manifest: Value,
    pub run_results: Value,
    pub exit_code: i32,
}

#[derive(Serialize)]
pub struct Report {
    pub verdict: &'static str,
    pub model: String,
    pub invocation_id: Option<String>,
    pub checks: BTreeMap<String, u64>,
    pub compiled_sha256: BTreeMap<String, String>,
    pub violations: Vec<String>,
    pub holds: Vec<String>,
    pub review_id: String,
    pub model_rows: Option<u64>,
}

fn identifier(s: &str) -> bool {
    !s.is_empty() && s.len() <= 63 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

impl Review {
    pub fn run(&self) -> Result<Report> {
        let p = &self.policy;
        ensure!(
            [&p.database, &p.schema, &p.alias]
                .iter()
                .all(|v| identifier(v)),
            "expected simple PostgreSQL identifiers"
        );
        let ids: BTreeSet<_> = p.tests.iter().chain([&p.model]).collect();
        ensure!(
            p.model.starts_with("model.")
                && (1..=256).contains(&p.tests.len())
                && ids.len() == p.tests.len() + 1
                && p.tests.iter().all(|id| id.starts_with("test.")),
            "require one model and distinct test IDs"
        );
        ensure!(
            ids.iter().all(|id| id.len() <= 512
                && id.split('.').count() >= 3
                && id.split('.').all(|v| !v.is_empty()
                    && v.bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'))),
            "invalid dbt ID"
        );
        ensure!(
            p.compiled_sha256.is_empty()
                || (p.compiled_sha256.keys().collect::<BTreeSet<_>>() == ids
                    && p.compiled_sha256
                        .values()
                        .all(|v| v.len() == 64 && v.bytes().all(|c| c.is_ascii_hexdigit()))),
            "pin every required model and test or omit pins"
        );
        let m = &self.manifest;
        let r = &self.run_results;
        let id = m["metadata"]["invocation_id"].as_str();
        let mut out = Report {
            verdict: "hold",
            model: p.model.clone(),
            invocation_id: id.map(str::to_owned),
            checks: BTreeMap::new(),
            compiled_sha256: BTreeMap::new(),
            violations: vec![],
            holds: vec![],
            review_id: String::new(),
            model_rows: None,
        };
        if m["metadata"]["dbt_schema_version"] != "https://schemas.getdbt.com/dbt/manifest/v12.json"
            || r["metadata"]["dbt_schema_version"]
                != "https://schemas.getdbt.com/dbt/run-results/v6.json"
            || m["metadata"]["adapter_type"] != "postgres"
            || m["metadata"]["dbt_version"]
                .as_str()
                .is_none_or(str::is_empty)
            || m["metadata"]["dbt_version"] != r["metadata"]["dbt_version"]
        {
            out.holds
                .push("unsupported or inconsistent dbt metadata".into());
        }
        if id.is_none_or(|s| s.trim().is_empty())
            || p.invocation_id.as_deref() != id
            || r["metadata"]["invocation_id"].as_str() != id
        {
            out.holds
                .push("missing or mismatched independent invocation ID".into());
        }
        if self.exit_code != 0 || r["args"]["which"] != "build" {
            out.holds.push("require a successful dbt build".into());
        }
        if r["args"]["empty"] != false
            || !r["args"]["sample"].is_null()
            || r["args"]["defer"] != false
        {
            out.holds
                .push("require a full build without empty, sample or defer".into());
        }
        let mut results = BTreeMap::new();
        for result in r["results"].as_array().context("missing results array")? {
            let node = result["unique_id"]
                .as_str()
                .context("result missing unique ID")?;
            ensure!(
                results.insert(node, result).is_none(),
                "duplicate result for {node}"
            );
            if !matches!(result["status"].as_str(), Some("success" | "pass" | "warn"))
                && !ids.contains(&node.to_owned())
            {
                out.holds
                    .push("other dbt node did not finish successfully".into());
            }
        }
        let relation = format!("\"{}\".\"{}\".\"{}\"", p.database, p.schema, p.alias);
        for key in ids {
            let node = &m["nodes"][key];
            let Some(result) = results.get(key.as_str()) else {
                out.holds.push(format!("{key} did not run"));
                continue;
            };
            if node["unique_id"] != key.as_str()
                || node["config"]["enabled"] != true
                || node["compiled"] != true
                || result["compiled"] != true
            {
                out.holds
                    .push(format!("{key} not enabled and compiled in both artifacts"));
            }
            if let Some(code) = node["compiled_code"]
                .as_str()
                .filter(|s| !s.trim().is_empty() && result["compiled_code"] == *s)
            {
                let digest = crate::wap::hex(&Sha256::digest(code.as_bytes()))?;
                if p.compiled_sha256
                    .get(key)
                    .is_some_and(|expected| !expected.eq_ignore_ascii_case(&digest))
                {
                    out.holds
                        .push(format!("{key} compiled SQL differs from approved version"));
                }
                out.compiled_sha256.insert(key.clone(), digest);
            } else {
                out.holds
                    .push(format!("{key} missing or inconsistent compiled SQL"));
            }
            if key == &p.model {
                out.model_rows = result["adapter_response"]["rows_affected"].as_u64();
                if !result["adapter_response"]["rows_affected"].is_null()
                    && out.model_rows.is_none()
                {
                    out.holds.push(format!("{key} invalid affected-row count"));
                }
                if node["resource_type"] != "model"
                    || node["config"]["materialized"] != "table"
                    || node["database"] != p.database
                    || node["schema"] != p.schema
                    || node["alias"] != p.alias
                    || node["relation_name"] != relation
                    || result["relation_name"] != relation
                    || result["status"] != "success"
                    || !result["failures"].is_null()
                {
                    out.holds
                        .push(format!("{key} did not produce the expected draft table"));
                }
            } else {
                let cfg = &node["config"];
                if cfg["fail_calc"] != "count(*)"
                    || !cfg["limit"].is_null()
                    || !cfg["where"].is_null()
                {
                    out.holds.push(format!(
                        "{key} must count all violations without a filter or limit"
                    ));
                }
                if node["resource_type"] != "test"
                    || !node["depends_on"]["nodes"]
                        .as_array()
                        .is_some_and(|deps| deps.iter().any(|v| *v == p.model))
                {
                    out.holds
                        .push(format!("{key} is not a direct test of {}", p.model));
                }
                match (result["status"].as_str(), result["failures"].as_u64()) {
                    (Some("pass"), Some(0)) => {
                        out.checks.insert(key.clone(), 0);
                    }
                    (Some("fail" | "warn" | "pass"), Some(n)) if n > 0 => {
                        out.checks.insert(key.clone(), n);
                        out.violations.push(format!("{key} reported {n} failures"));
                    }
                    _ => out
                        .holds
                        .push(format!("{key} lacks a clean completed result")),
                }
            }
        }
        out.verdict = if !out.violations.is_empty() {
            "reject"
        } else if out.holds.is_empty() {
            "pass"
        } else {
            "hold"
        };
        out.review_id =
            crate::wap::digest(("sketchy-dbt-v1", p, m, r, self.exit_code, out.verdict))?;
        Ok(out)
    }
}

/// Local trusted job only. Neither transport opens caller-supplied paths.
pub fn load(policy: &Path, dir: &Path, exit_code: i32) -> Result<Review> {
    fn read(path: &Path, max: u64) -> Result<Value> {
        let file = fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
        let meta = file.metadata()?;
        ensure!(
            meta.is_file() && meta.len() <= max,
            "expected a regular file within size limit"
        );
        let mut bytes = vec![];
        file.take(max + 1).read_to_end(&mut bytes)?;
        ensure!(bytes.len() as u64 <= max, "artifact exceeds size limit");
        Ok(serde_json::from_slice::<Arguments>(&bytes)?.0)
    }
    Ok(Review {
        policy: serde_json::from_value(read(policy, 1 << 20)?)?,
        manifest: read(&dir.join("manifest.json"), 128 << 20)?,
        run_results: read(&dir.join("run_results.json"), 64 << 20)?,
        exit_code,
    })
}
