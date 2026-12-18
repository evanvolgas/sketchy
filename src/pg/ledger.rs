//! Optional control identity. A trusted upstream system owns both the
//! close record and the version stamp on the active ledger rows.
use super::{table, unsigned};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use tokio_postgres::Transaction;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Guard {
    pub manifest: String,
    pub version: i64,
}
#[derive(Serialize)]
pub(super) struct Status<'a> {
    required: &'a Guard,
    entries: usize,
    observed_version: Option<i64>,
    closed: Option<bool>,
    declared_rows: Option<i64>,
    rows_with_wrong_version: u64,
    pub reason: Option<&'static str>,
}
impl Guard {
    pub async fn inspect<'a>(
        &'a self,
        tx: &Transaction<'_>,
        source: &str,
        t: &str,
        tick: u64,
        rows: u64,
    ) -> Result<Status<'a>> {
        let relation = table(&self.manifest)?;
        let ledger = table(source)?;
        // Two records are already ambiguous. Avoid unbounded metadata fetches.
        let records = tx
            .query(
                &format!(
                    "SELECT version,closed,expected_rows FROM {relation}
            WHERE ledger=$1 AND tick={tick} LIMIT 2"
                ),
                &[&source],
            )
            .await?;
        let (observed_version, closed, declared_rows) = if let [row] = &records[..] {
            (
                row.try_get::<_, Option<i64>>(0)?,
                row.try_get::<_, Option<bool>>(1)?,
                row.try_get::<_, Option<i64>>(2)?,
            )
        } else {
            (None, None, None)
        };
        let counts=tx.query_one(&format!("SELECT count(*) FILTER (WHERE sketchy_version IS DISTINCT FROM $1::bigint),count(*)
            FROM {ledger} WHERE {t}={tick}"),&[&self.version]).await?;
        let wrong = unsigned(&counts, 0)?;
        ensure!(
            unsigned(&counts, 1)? == rows,
            "ledger changed within snapshot"
        );
        let reason = match records.len() {
            0 => Some("no close record for the requested ledger window"),
            2 => Some("multiple close records for the ledger window"),
            _ if observed_version != Some(self.version) => {
                Some("ledger close record has the wrong version")
            }
            _ if closed != Some(true) => Some("ledger window is not closed"),
            _ if declared_rows != Some(i64::try_from(rows)?) => {
                Some("ledger row count differs from close record")
            }
            _ if wrong > 0 => Some("ledger includes rows without the required version"),
            _ => None,
        };
        Ok(Status {
            required: self,
            entries: records.len(),
            observed_version,
            closed,
            declared_rows,
            rows_with_wrong_version: wrong,
            reason,
        })
    }
}
