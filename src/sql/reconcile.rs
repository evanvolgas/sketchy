//! One aggregate over two immutable, independently sourced relations. No raw
//! keys or values leave the warehouse. Never join duplicates many to many.
use super::{Dialect, Plan, check_name};
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Integer,
    Text,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Column {
    column: String,
    /// Both sources must use the same type. Integers must be exact and text unpadded.
    kind: Kind,
}

impl Kind {
    fn expression(&self, dialect: Dialect, column: &str) -> String {
        let x = dialect.quote(column);
        match self {
            Kind::Integer => x,
            Kind::Text => dialect.bytes(&x),
        }
    }
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Binding {
    revision: crate::wap::Revision,
    /// Immutable snapshot identifier issued by the independent source.
    reference_revision: String,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Reconcile {
    /// Required when attaching the result to an audit.
    binding: Option<Binding>,
    candidate: Plan,
    reference: Plan,
    /// One to four key columns. Null or repeated keys are never matched.
    keys: Vec<Column>,
    /// One to sixteen columns with the same names on both sides.
    fields: Vec<Column>,
    tick: u64,
    /// From an independent manifest for this exact window.
    expected_rows: u64,
    /// When decoding, supply the issued plan ID, ordered counts and independently verified finality.
    plan_id: Option<String>,
    row: Option<Vec<u64>>,
    complete: Option<bool>,
}

#[derive(Debug, Serialize)]
pub struct Reconciliation {
    pub status: &'static str,
    pub plan_id: String,
    pub counts: BTreeMap<&'static str, u64>,
    pub field_mismatches: BTreeMap<String, u64>,
    pub checks: BTreeMap<&'static str, u64>,
}

const COLUMNS: [&str; 12] = [
    "candidate_rows",
    "reference_rows",
    "candidate_null_keys",
    "reference_null_keys",
    "candidate_duplicate_keys",
    "reference_duplicate_keys",
    "ambiguous_candidate_rows",
    "ambiguous_reference_rows",
    "missing_keys",
    "extra_keys",
    "compared_keys",
    "different_keys",
];

mod references;
pub(crate) use references::ReferenceResult;
pub use references::References;

fn tables(candidate: &Plan, reference: &Plan, tick: u64) -> Result<(String, String)> {
    let d = candidate.dialect;
    ensure!(d == reference.dialect, "different SQL dialects");
    let draft = candidate.table(tick)?;
    let source = reference.table(tick)?;
    // Reject an ambiguous short name as well as an exact self-comparison.
    // Two different Iceberg snapshots can share a table. Aliases and
    // views still need independent review at the source.
    let same_name = candidate
        .relation
        .rsplit('.')
        .zip(reference.relation.rsplit('.'))
        .all(|(a, b)| a.eq_ignore_ascii_case(b));
    let snapshot = |p: &Plan| p.snapshot_id.as_ref().and_then(|s| s.parse::<u64>().ok());
    ensure!(
        !same_name || snapshot(candidate) != snapshot(reference),
        "use distinct, unambiguous relations or different Iceberg snapshots"
    );
    Ok((draft, source))
}

impl Reconcile {
    fn statement(&self) -> Result<String> {
        let d = self.candidate.dialect;
        let (draft, source) = tables(&self.candidate, &self.reference, self.tick)?;
        ensure!(
            (1..=4).contains(&self.keys.len()) && (1..=16).contains(&self.fields.len()),
            "expected 1..4 keys and 1..16 comparison fields"
        );
        let mut names = BTreeSet::new();
        for c in self.keys.iter().chain(&self.fields) {
            check_name(&c.column, false)?;
            ensure!(
                names.insert(c.column.to_ascii_lowercase())
                    && ![&self.candidate.tick_column, &self.reference.tick_column]
                        .iter()
                        .any(|s| s.eq_ignore_ascii_case(&c.column)),
                "duplicate column or reused tick column"
            );
        }
        let keys = (0..self.keys.len())
            .map(|i| format!("k{i}"))
            .collect::<Vec<_>>();
        let cols = self
            .keys
            .iter()
            .zip(&keys)
            .map(|(k, alias)| format!("{} AS {alias}", k.kind.expression(d, &k.column)))
            .chain(
                self.fields
                    .iter()
                    .enumerate()
                    .map(|(i, c)| format!("{} AS v{i}", c.kind.expression(d, &c.column))),
            )
            .collect::<Vec<_>>()
            .join(", ");
        let rows = |side: u8, table: String, plan: &Plan| {
            format!(
                "SELECT {side} AS sk_side, {cols} FROM {table} WHERE {} = {}",
                d.quote(&plan.tick_column),
                self.tick
            )
        };
        let a = rows(1, draft, &self.candidate);
        let b = rows(0, source, &self.reference);
        let valid = keys
            .iter()
            .map(|k| format!("{k} IS NOT NULL"))
            .collect::<Vec<_>>()
            .join(" AND ");
        // Exactly one non-null or two distinct values differ on a 1:1 pair.
        let differences = (0..self.fields.len())
            .map(|i| format!(
                "CASE WHEN COUNT(v{i}) = 1 OR COUNT(DISTINCT v{i}) > 1 THEN 1 ELSE 0 END AS diff{i}"
            ))
            .collect::<Vec<_>>()
            .join(", ");
        let group = keys.join(", ");
        let mut totals = vec![
            "COALESCE(SUM(nc), 0)".to_owned(),
            "COALESCE(SUM(nr), 0)".to_owned(),
        ];
        for (condition, amount) in [
            ("valid_key = 0", "nc"),
            ("valid_key = 0", "nr"),
            ("valid_key = 1 AND nc > 1", "1"),
            ("valid_key = 1 AND nr > 1", "1"),
            ("valid_key = 1 AND (nc > 1 OR nr > 1)", "nc"),
            ("valid_key = 1 AND (nc > 1 OR nr > 1)", "nr"),
            ("valid_key = 1 AND nc = 0 AND nr = 1", "1"),
            ("valid_key = 1 AND nr = 0 AND nc = 1", "1"),
            ("paired = 1", "1"),
        ] {
            totals.push(format!(
                "COALESCE(SUM(CASE WHEN {condition} THEN {amount} ELSE 0 END), 0)"
            ));
        }
        let flags = (0..self.fields.len())
            .map(|i| format!("diff{i} = 1"))
            .collect::<Vec<_>>()
            .join(" OR ");
        totals.push(format!(
            "COUNT(CASE WHEN paired = 1 AND ({flags}) THEN 1 END)"
        ));
        for i in 0..self.fields.len() {
            totals.push(format!(
                "COUNT(CASE WHEN paired = 1 AND diff{i} = 1 THEN 1 END)"
            ));
        }
        Ok(format!(
            "SELECT {} FROM (
    SELECT sk_groups.*, CASE WHEN valid_key = 1 AND nc = 1 AND nr = 1 THEN 1 ELSE 0 END AS paired
    FROM (
        SELECT CASE WHEN {valid} THEN 1 ELSE 0 END AS valid_key,
               SUM(sk_side) AS nc, COUNT(*) - SUM(sk_side) AS nr, {differences}
        FROM ({a} UNION ALL {b}) AS sk_rows GROUP BY {group}
    ) AS sk_groups
) AS sk_pairs",
            totals.join(", ")
        ))
    }

    fn plan(&self) -> Result<(String, String)> {
        let sql = self.statement()?;
        let id = crate::wap::digest((
            "sql-reconcile-v1",
            &self.candidate,
            &self.reference,
            &sql,
            &self.keys,
            &self.fields,
            self.expected_rows,
        ))?;
        let id = match &self.binding {
            Some(binding) => {
                ensure!(
                    !binding.reference_revision.trim().is_empty(),
                    "missing reference revision"
                );
                crate::wap::digest(("sql-reconcile-bound-v1", id, binding))?
            }
            None => id,
        };
        Ok((sql, id))
    }

    pub fn run(&self) -> Result<Value> {
        let (sql, id) = self.plan()?;
        if self.row.is_none() {
            ensure!(
                self.plan_id.is_none() && self.complete.is_none(),
                "supply plan_id, row and complete together"
            );
            return Ok(json!({"plan_id":id,"sql":sql,"columns":COLUMNS,
                "then_field_mismatches":self.fields.iter().map(|c|&c.column).collect::<Vec<_>>() }));
        }
        Ok(serde_json::to_value(self.decode(id)?)?)
    }

    pub(crate) fn for_audit(&self, audit: &crate::wap::Audit) -> Result<Reconciliation> {
        ensure!(
            self.binding
                .as_ref()
                .is_some_and(|b| b.revision == audit.revision)
                && self.tick == audit.tick
                && self.expected_rows == audit.expected_rows,
            "reconciliation requires the same sealed revision, tick and expected count"
        );
        ensure!(
            audit.contract.limits.contains_key("reconciliation_errors")
                && !audit.checks.contains_key("reconciliation_errors"),
            "require a reconciliation_errors limit and omit the manual count"
        );
        let (_, id) = self.plan()?;
        let mut result = self.decode(id)?;
        if result.counts["candidate_rows"] != audit.expected_rows {
            result.status = "candidate_count_mismatch";
            result.checks.clear();
        }
        Ok(result)
    }

    fn decode(&self, id: String) -> Result<Reconciliation> {
        let row = self
            .row
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing reconciliation counts"))?;
        ensure!(
            self.plan_id.as_deref() == Some(&id) && self.complete.is_some(),
            "missing finality or mismatched plan"
        );
        ensure!(
            row.len() == COLUMNS.len() + self.fields.len(),
            "unexpected count vector length"
        );
        let (fixed, fields) = row.split_at(COLUMNS.len());
        // Use wide intermediates so inconsistent counts cannot wrap.
        let [c, r, cn, rn, cd, rd, ca, ra, missing, extra, pairs, diff] =
            <[u64; 12]>::try_from(fixed)?.map(u128::from);
        ensure!(
            c == cn + ca + extra + pairs
                && r == rn + ra + missing + pairs
                && 2 * cd <= ca
                && 2 * rd <= ra
                && (cd != 0 || ca <= rd)
                && (rd != 0 || ra <= cd)
                && diff <= pairs
                && fields.iter().all(|&x| u128::from(x) <= diff)
                && diff <= fields.iter().map(|&x| u128::from(x)).sum(),
            "inconsistent reconciliation counts"
        );
        let status = if self.complete != Some(true) {
            "incomplete"
        } else if r != u128::from(self.expected_rows) || rn + rd != 0 {
            "invalid_reference"
        } else if missing + extra + cn + cd + diff != 0 {
            "mismatch"
        } else {
            "matched"
        };
        let checks = match status {
            "matched" | "mismatch" => BTreeMap::from([(
                "reconciliation_errors",
                u64::try_from(cn + cd + missing + extra + diff)?,
            )]),
            _ => BTreeMap::new(),
        };
        let counts = COLUMNS.into_iter().zip(fixed.iter().copied()).collect();
        let field_mismatches = self
            .fields
            .iter()
            .map(|f| f.column.clone())
            .zip(fields.iter().copied())
            .collect();
        Ok(Reconciliation {
            status,
            plan_id: id,
            counts,
            field_mismatches,
            checks,
        })
    }
}
