//! Read-only aggregate SQL. The caller executes it under its own identity and
//! verifies window finality. No SQL fragments or credentials are accepted.
use crate::{Counts, Policy, Window};
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fmt::Write;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Dialect {
    Postgres,
    MySql,
    Snowflake,
    BigQuery,
    /// Trino SQL over the Iceberg connector.
    Iceberg,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub dialect: Dialect,
    /// Table name with optional dot-separated namespace.
    pub relation: String,
    /// Integer window number already assigned by the producer.
    pub tick_column: String,
    /// Iceberg only. Pass a decimal string to preserve all 64 bits in JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_id: Option<String>,
}

fn check_name(name: &str, project: bool) -> Result<()> {
    ensure!(
        name.len() <= 63
            && name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            && name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'_' || (project && c == b'-')),
        "expected a simple SQL identifier of at most 63 ASCII characters"
    );
    Ok(())
}

impl Dialect {
    fn quote(self, name: &str) -> String {
        match self {
            Self::MySql | Self::BigQuery => format!("`{name}`"),
            _ => format!("\"{name}\""),
        }
    }

    fn numeric(self, column: &str, cuts: &[f64]) -> Vec<String> {
        let ty = match self {
            Self::Postgres => "DOUBLE PRECISION",
            Self::Snowflake => "FLOAT",
            Self::BigQuery => "FLOAT64",
            Self::MySql | Self::Iceberg => "DOUBLE",
        };
        let x = format!("CAST({column} AS {ty})");
        let invalid = match self {
            Self::Postgres | Self::Snowflake => {
                format!("{x} IN (CAST('NaN' AS {ty}), CAST('inf' AS {ty}), CAST('-inf' AS {ty}))")
            }
            Self::BigQuery => format!("IS_NAN({x}) OR IS_INF({x})"),
            Self::Iceberg => format!("NOT is_finite({x})"),
            // MySQL inputs must be finite, typed numeric values.
            Self::MySql => "1 = 0".into(),
        };
        let cuts: Vec<_> = cuts
            .iter()
            .map(|c| format!("CAST('{c:e}' AS {ty})"))
            .collect();
        let mut predicates = vec![invalid.clone()];
        // Only the two open-ended bins can include infinities or an ordered NaN.
        predicates.push(format!("NOT ({invalid}) AND {x} < {}", cuts[0]));
        for pair in cuts.windows(2) {
            predicates.push(format!("{x} >= {} AND {x} < {}", pair[0], pair[1]));
        }
        predicates.push(format!(
            "NOT ({invalid}) AND {x} >= {}",
            cuts[cuts.len() - 1]
        ));
        predicates
    }

    fn categories(self, column: &str, levels: &[String]) -> Vec<String> {
        // Compare UTF-8 bytes even if the source collation ignores case or
        // trailing spaces. Hex encoding keeps values out of SQL syntax.
        let x = match self {
            Self::Postgres => format!("convert_to({column}, 'UTF8')"),
            Self::MySql => format!("CAST(CONVERT({column} USING utf8mb4) AS BINARY)"),
            Self::BigQuery => format!("CAST({column} AS BYTES)"),
            Self::Snowflake => format!("TO_BINARY({column}, 'UTF-8')"),
            Self::Iceberg => format!("to_utf8({column})"),
        };
        let literals: Vec<_> = levels
            .iter()
            .map(|level| {
                let mut hex = String::with_capacity(level.len() * 2);
                for byte in level.bytes() {
                    write!(hex, "{byte:02X}").unwrap();
                }
                match self {
                    Self::Postgres => format!("decode('{hex}', 'hex')"),
                    Self::MySql => format!("X'{hex}'"),
                    Self::BigQuery | Self::Iceberg => format!("FROM_HEX('{hex}')"),
                    Self::Snowflake => format!("TO_BINARY('{hex}', 'HEX')"),
                }
            })
            .collect();
        let mut predicates = vec!["1 = 0".into()];
        predicates.extend(literals.iter().map(|literal| format!("{x} = {literal}")));
        predicates.push(format!("{x} NOT IN ({})", literals.join(", ")));
        predicates
    }
}

impl Plan {
    fn source(&self, policy: &Policy, tick: u64) -> Result<String> {
        policy.validate()?;
        ensure!(tick <= i64::MAX as u64, "tick exceeds SQL BIGINT");
        check_name(&policy.layout.column, false)?;
        check_name(&self.tick_column, false)?;
        // Keep statement size bounded even when clients submit large dictionaries.
        ensure!(
            policy.layout.levels.iter().all(|s| s.len() <= 1024)
                && policy.layout.levels.iter().map(String::len).sum::<usize>() <= 65536,
            "SQL level dictionary exceeds 1024 bytes per level or 64 KiB in total"
        );
        let parts: Vec<_> = self.relation.splitn(4, '.').collect();
        let max = match self.dialect {
            Dialect::Postgres | Dialect::MySql => 2,
            _ => 3,
        };
        ensure!(parts.len() <= max, "too many relation components");
        for (i, name) in parts.iter().enumerate() {
            check_name(
                name,
                self.dialect == Dialect::BigQuery && i == 0 && parts.len() == 3,
            )?;
        }
        let mut relation = if self.dialect == Dialect::BigQuery {
            self.dialect.quote(&self.relation)
        } else {
            parts
                .iter()
                .map(|s| self.dialect.quote(s))
                .collect::<Vec<_>>()
                .join(".")
        };
        ensure!(
            (self.dialect == Dialect::Iceberg) == self.snapshot_id.is_some(),
            "snapshot_id required for Iceberg and forbidden elsewhere"
        );
        if let Some(id) = &self.snapshot_id {
            ensure!(
                id.len() <= 19 && id.bytes().all(|c| c.is_ascii_digit()),
                "invalid snapshot ID"
            );
            let snapshot = id.parse::<i64>()?;
            ensure!(snapshot > 0, "expected a positive snapshot ID");
            write!(relation, " FOR VERSION AS OF {snapshot}")?;
        }
        Ok(relation)
    }

    /// Return a single SELECT. Its only result row contains total rows, nulls,
    /// invalids, and the layout's ordered bin counts. Empty input yields zeros.
    pub fn query(&self, policy: &Policy, tick: u64) -> Result<String> {
        self.batch_query(std::slice::from_ref(policy), tick)
    }

    /// One statement for one consistent table window. The total is emitted once.
    pub fn batch_query(&self, policies: &[Policy], tick: u64) -> Result<String> {
        ensure!(
            (1..=32).contains(&policies.len()),
            "expected 1..32 policies"
        );
        let mut series = std::collections::HashSet::new();
        let mut sql = String::from("SELECT COUNT(*) AS sk_total");
        let source = self.source(&policies[0], tick)?;
        if self.dialect == Dialect::Postgres
            && policies.len() == 1
            && policies[0].layout.cuts.len() >= 15
        {
            return self.postgres_histogram(&source, &policies[0], tick);
        }
        let mut width = 1;
        for (i, policy) in policies.iter().enumerate() {
            if i > 0 {
                self.source(policy, tick)?;
            }
            ensure!(series.insert(&policy.series), "duplicate series");
            width += 2 + policy.layout.width();
            ensure!(width <= 1000, "query exceeds 1000 result columns");
            let prefix = if policies.len() == 1 {
                "sk".into()
            } else {
                format!("sk{i}")
            };
            self.append_counts(&mut sql, policy, &prefix)?;
            ensure!(sql.len() <= 512 * 1024, "query exceeds 512 KiB");
        }
        write!(
            sql,
            "\nFROM {source}\nWHERE {} = {tick}",
            self.dialect.quote(&self.tick_column)
        )?;
        ensure!(sql.len() <= 512 * 1024, "query exceeds 512 KiB");
        Ok(sql)
    }

    // Assign each row to a single bucket before pivoting the much smaller
    // group counts. Preserves the result schema, including empty windows.
    fn postgres_histogram(&self, source: &str, policy: &Policy, tick: u64) -> Result<String> {
        let layout = &policy.layout;
        ensure!(
            3 + layout.width() <= 1000,
            "query exceeds 1000 result columns"
        );
        let x = format!(
            "CAST({} AS DOUBLE PRECISION)",
            self.dialect.quote(&layout.column)
        );
        let cuts = layout
            .cuts
            .iter()
            .map(|c| format!("'{c:e}'"))
            .collect::<Vec<_>>()
            .join(", ");
        let mut sql = String::from("SELECT COALESCE(SUM(n), 0)::bigint AS sk_total");
        for i in -2..layout.width() as i32 {
            let field = match i {
                -2 => "nulls".to_string(),
                -1 => "invalid".to_string(),
                _ => format!("bin_{i}"),
            };
            write!(
                sql,
                ",\n  COALESCE(MAX(n) FILTER (WHERE bucket = {i}), 0) AS sk_{field}"
            )?;
        }
        write!(
            sql,
            "
FROM (
  SELECT CASE WHEN {x} IS NULL THEN -2
    WHEN {x} IN ('NaN', 'inf', '-inf') THEN -1
    ELSE pg_catalog.width_bucket({x}, ARRAY[{cuts}]::double precision[]) END AS bucket,
    COUNT(*) AS n
  FROM {source}
  WHERE {} = {tick}
  GROUP BY 1
) AS sk_groups",
            self.dialect.quote(&self.tick_column)
        )?;
        ensure!(sql.len() <= 512 * 1024, "query exceeds 512 KiB");
        Ok(sql)
    }

    fn append_counts(&self, sql: &mut String, policy: &Policy, prefix: &str) -> Result<()> {
        let layout = &policy.layout;
        let x = self.dialect.quote(&layout.column);
        let predicates = if layout.cuts.is_empty() {
            self.dialect.categories(&x, &layout.levels)
        } else {
            self.dialect.numeric(&x, &layout.cuts)
        };
        write!(
            sql,
            ",\n  COUNT(CASE WHEN {x} IS NULL THEN 1 END) AS {prefix}_nulls"
        )?;
        for (i, predicate) in predicates.iter().enumerate() {
            let alias = if i == 0 {
                format!("{prefix}_invalid")
            } else {
                format!("{prefix}_bin_{}", i - 1)
            };
            write!(
                sql,
                ",\n  COUNT(CASE WHEN {predicate} THEN 1 END) AS {alias}"
            )?;
        }
        Ok(())
    }

    pub fn batch_decode(
        &self,
        policies: &[Policy],
        tick: u64,
        row: &[u64],
        complete: bool,
    ) -> Result<Vec<Window>> {
        self.batch_query(policies, tick)?;
        let expected = 1 + policies.iter().map(|p| p.layout.width() + 2).sum::<usize>();
        ensure!(row.len() == expected, "wrong result width");
        let mut cursor = 1;
        policies
            .iter()
            .map(|p| {
                let start = cursor;
                cursor += p.layout.width() + 2;
                let mut counts = vec![row[0]];
                counts.extend_from_slice(&row[start..cursor]);
                let mut w = self.decode(p, tick, &counts)?;
                w.complete = complete;
                Ok(w)
            })
            .collect()
    }

    /// Decode one finalized aggregate. The executor must match the exact plan,
    /// policy, tick and source revision and confirm completeness before calling.
    pub fn decode(&self, policy: &Policy, tick: u64, row: &[u64]) -> Result<Window> {
        self.source(policy, tick)?;
        ensure!(
            row.len() == 3 + policy.layout.width(),
            "unexpected SQL result width"
        );
        ensure!(
            row[2] == 0 || (!policy.layout.cuts.is_empty() && self.dialect != Dialect::MySql),
            "this SQL plan cannot produce nonzero invalid counts"
        );
        let counts = Counts {
            bins: row[3..].to_vec(),
            nulls: row[1],
            invalid: row[2],
        };
        counts.validate(&policy.layout)?;
        ensure!(
            counts.rows() == row[0],
            "SQL row count disagrees with profile"
        );
        Ok(Window {
            series: policy.series.clone(),
            layout: policy.layout.clone(),
            tick,
            complete: true,
            counts,
        })
    }
}
