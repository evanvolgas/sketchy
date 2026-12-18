//! Many children may share one parent. Count distinct missing keys and
//! affected rows separately. Never let two duplicate groups join row by row.
use super::{Kind, Plan, check_name, tables};
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Key {
    child: String,
    parent: String,
    kind: Kind,
}

#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    candidate_commit: String,
    child_output: String,
    parent_output: String,
}

#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct References {
    /// Required when attaching the result to audit_release. Pin exact output aliases and commit.
    binding: Option<Binding>,
    child: Plan,
    parent: Plan,
    /// One to four required key components with matching physical types.
    keys: Vec<Key>,
    /// Both inputs must expose the entire reference scope at this tick.
    tick: u64,
    expected_child_rows: u64,
    expected_parent_rows: u64,
    /// Return the plan ID, ordered counts and independently verified finality together.
    plan_id: Option<String>,
    row: Option<Vec<u64>>,
    complete: Option<bool>,
}

const COLUMNS: [&str; 10] = [
    "child_rows",
    "parent_rows",
    "child_null_rows",
    "parent_null_rows",
    "duplicate_parent_keys",
    "duplicate_parent_rows",
    "orphan_keys",
    "orphan_rows",
    "ambiguous_rows",
    "matched_rows",
];

#[derive(Serialize)]
pub(crate) struct ReferenceResult<'a> {
    pub(crate) status: &'static str,
    pub(crate) plan_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    binding: Option<&'a Binding>,
    counts: BTreeMap<&'static str, &'a u64>,
    pub(crate) checks: BTreeMap<&'static str, u64>,
}

impl References {
    fn statement(&self) -> Result<String> {
        let (child, parent) = tables(&self.child, &self.parent, self.tick)?;
        ensure!((1..=4).contains(&self.keys.len()), "expected 1..4 keys");
        let rows = |plan: &Plan, table: String, is_child: bool| -> Result<String> {
            let mut names = BTreeSet::from([plan.tick_column.to_ascii_lowercase()]);
            let mut cols = Vec::new();
            for (i, k) in self.keys.iter().enumerate() {
                let name = if is_child { &k.child } else { &k.parent };
                check_name(name, false)?;
                ensure!(
                    names.insert(name.to_ascii_lowercase()),
                    "duplicate key or reused tick column"
                );
                cols.push(format!("{} AS k{i}", k.kind.expression(plan.dialect, name)));
            }
            Ok(format!(
                "SELECT {} AS sk_child, {} FROM {table} WHERE {} = {}",
                u8::from(is_child),
                cols.join(", "),
                plan.dialect.quote(&plan.tick_column),
                self.tick
            ))
        };
        let a = rows(&self.child, child, true)?;
        let b = rows(&self.parent, parent, false)?;
        let keys = (0..self.keys.len())
            .map(|i| format!("k{i}"))
            .collect::<Vec<_>>();
        let group = keys.join(", ");
        let valid = keys
            .iter()
            .map(|k| format!("{k} IS NOT NULL"))
            .collect::<Vec<_>>()
            .join(" AND ");
        let mut totals = vec![
            "COALESCE(SUM(nc), 0)".to_string(),
            "COALESCE(SUM(np), 0)".to_string(),
        ];
        for (condition, count) in [
            ("valid_key = 0", "nc"),
            ("valid_key = 0", "np"),
            ("valid_key = 1 AND np > 1", "1"),
            ("valid_key = 1 AND np > 1", "np"),
            ("valid_key = 1 AND np = 0", "1"),
            ("valid_key = 1 AND np = 0", "nc"),
            ("valid_key = 1 AND np > 1", "nc"),
            ("valid_key = 1 AND np = 1", "nc"),
        ] {
            totals.push(format!(
                "COALESCE(SUM(CASE WHEN {condition} THEN {count} ELSE 0 END), 0)"
            ));
        }
        Ok(format!(
            "SELECT {} FROM (
    SELECT CASE WHEN {valid} THEN 1 ELSE 0 END AS valid_key,
           SUM(sk_child) AS nc, COUNT(*) - SUM(sk_child) AS np
    FROM ({a} UNION ALL {b}) AS sk_rows GROUP BY {group}
) AS sk_groups",
            totals.join(", ")
        ))
    }

    fn plan(&self) -> Result<(String, String)> {
        let sql = self.statement()?;
        let id = crate::wap::digest((
            "sql-references-v1",
            &self.child,
            &self.parent,
            &self.keys,
            &sql,
            self.expected_child_rows,
            self.expected_parent_rows,
        ))?;
        let id = if let Some(binding) = &self.binding {
            ensure!(
                !binding.candidate_commit.trim().is_empty()
                    && !binding.child_output.trim().is_empty()
                    && !binding.parent_output.trim().is_empty()
                    && binding.child_output != binding.parent_output,
                "expected distinct aliases and a release commit"
            );
            crate::wap::digest(("sql-references-release-v1", id, binding))?
        } else {
            id
        };
        Ok((id, sql))
    }

    pub fn run(self) -> Result<Value> {
        let (id, sql) = self.plan()?;
        if self.row.is_none() {
            ensure!(
                self.plan_id.is_none() && self.complete.is_none(),
                "supply plan_id, row and complete together"
            );
            return Ok(json!({"plan_id":id,"sql":sql,"columns":COLUMNS}));
        }
        Ok(serde_json::to_value(self.decode(id)?)?)
    }

    pub(crate) fn for_release(&self, release: &crate::wap::Release) -> Result<ReferenceResult<'_>> {
        let Some(b) = &self.binding else {
            anyhow::bail!("foreign key requires a release binding")
        };
        ensure!(
            release.candidate_commit == b.candidate_commit
                && release.manifest.get(&b.child_output).is_some_and(
                    |m| m.tick == self.tick && m.expected_rows == self.expected_child_rows
                )
                && release.manifest.get(&b.parent_output).is_some_and(
                    |m| m.tick == self.tick && m.expected_rows == self.expected_parent_rows
                ),
            "foreign key commit, aliases, tick or expected rows differ from manifest"
        );
        for name in ["orphan_keys", "null_child_rows"] {
            ensure!(
                release.limits.contains_key(name) && !release.checks.contains_key(name),
                "require both foreign key limits and omit their manual counts"
            );
        }
        self.decode(self.plan()?.0)
    }

    fn decode(&self, id: String) -> Result<ReferenceResult<'_>> {
        let Some(row) = &self.row else {
            anyhow::bail!("foreign key requires an aggregate row")
        };
        ensure!(
            self.plan_id.as_deref() == Some(&id) && self.complete.is_some(),
            "missing finality or mismatched plan"
        );
        let [c, p, cn, pn, dk, dr, ok, orphan, ambiguous, matched] =
            <[u64; 10]>::try_from(row.as_slice())?.map(u128::from);
        ensure!(
            c == cn + orphan + ambiguous + matched
                && pn + dr <= p
                && 2 * dk <= dr
                && (dk == 0) == (dr == 0)
                && (dk > 0 || ambiguous == 0)
                && (matched == 0 || pn + dr < p)
                && ok <= orphan
                && (ok == 0) == (orphan == 0),
            "inconsistent foreign key counts"
        );
        let (status, checks) = if self.complete != Some(true) {
            ("incomplete", BTreeMap::new())
        } else if c != u128::from(self.expected_child_rows)
            || p != u128::from(self.expected_parent_rows)
        {
            ("row_count_mismatch", BTreeMap::new())
        } else if pn + dr != 0 {
            ("invalid_parent", BTreeMap::new())
        } else {
            let status = if cn + orphan == 0 {
                "matched"
            } else {
                "mismatch"
            };
            (
                status,
                BTreeMap::from([("orphan_keys", row[6]), ("null_child_rows", row[2])]),
            )
        };
        let counts = COLUMNS.into_iter().zip(row).collect::<BTreeMap<_, _>>();
        Ok(ReferenceResult {
            status,
            plan_id: id,
            counts,
            checks,
            binding: self.binding.as_ref(),
        })
    }
}
