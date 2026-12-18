//! Trusted job-side PostgreSQL collector for sealed, bounded key/value drafts.
//! Nothing here is registered as an MCP or HTTP command.
mod ledger;
use crate::{
    Policy, Window, dbt,
    sql::{Dialect, Plan},
    wap::{Audit, Contract, EvidenceSet, Mode, Revision},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, net::IpAddr, time::Duration};
use tokio_postgres::{
    Config, IsolationLevel, Transaction,
    config::{Host, SslMode},
    types::Type,
};
use tokio_postgres_rustls::MakeRustlsConnect;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct History {
    tick: u64,
    expected_rows: u64,
}

// Counts are disjoint key groups. Each side can contribute a group with
// a NULL key. Amounts use the source unit and only unambiguous numeric pairs.
#[derive(Serialize)]
struct Differences {
    null_key_groups: u64,
    missing_from_draft: u64,
    extra_in_draft: u64,
    ambiguous_keys: u64,
    null_disagreements: u64,
    wrong_values: u64,
    net_change: String,
    absolute_change: String,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    database: String,
    role: String,
    dataset: String,
    scope: String,
    base_revision: String,
    base_generation: u64,
    candidate_revision: String,
    attempt_id: Option<u64>,
    tick: u64,
    expected_rows: u64,
    complete: bool,
    candidate: String,
    published: Option<String>,
    published_rows: Option<u64>,
    history: String,
    training: Vec<History>,
    /// Optional independently retained fingerprint of the exact comparison profiles.
    approved_reference_digest: Option<String>,
    ledger: String,
    ledger_guard: Option<ledger::Guard>,
    key_column: String,
    tick_column: String,
    contract: Contract,
}

fn ident(name: &str) -> Result<String> {
    ensure!(
        name.len() <= 63
            && name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
        "expected a simple SQL identifier"
    );
    Ok(format!("\"{name}\""))
}
fn table(relation: &str) -> Result<String> {
    let (schema, name) = relation
        .split_once('.')
        .context("require schema.relation")?;
    Ok(format!("{}.{}", ident(schema)?, ident(name)?))
}

fn connection(dsn: &str) -> Result<Config> {
    let mut cfg = dsn
        .parse::<Config>()
        .map_err(|_| anyhow::anyhow!("invalid SKETCHY_PG_DSN"))?;
    ensure!(
        cfg.get_hosts().len() == 1 && cfg.get_hostaddrs().is_empty() && cfg.get_options().is_none(),
        "require one host and no hostaddr or session options"
    );
    if cfg.get_ssl_mode() == SslMode::Disable {
        let Host::Tcp(host) = &cfg.get_hosts()[0] else {
            bail!("local demo requires a loopback IP")
        };
        ensure!(
            host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback()),
            "sslmode=disable is restricted to loopback IPs"
        );
    } else {
        cfg.ssl_mode(SslMode::Require);
    }
    cfg.connect_timeout(Duration::from_secs(8))
        .application_name("sketchy-audit");
    Ok(cfg)
}

impl Job {
    fn validate(&self, dbt: Option<&dbt::Contract>) -> Result<()> {
        self.contract.digest()?;
        ensure!(
            self.attempt_id
                .is_none_or(|n| (1..=i64::MAX as u64).contains(&n)),
            "expected a positive publisher attempt"
        );
        ensure!(
            self.contract.fields.len() == 1,
            "pilot collector requires one numeric field"
        );
        let layout = &self.contract.fields[0].policy.layout;
        ensure!(
            !layout.cuts.is_empty(),
            "pilot requires integer values and numeric cuts"
        );
        for name in [
            &self.key_column,
            &self.tick_column,
            &layout.column,
            &self.database,
            &self.role,
        ] {
            ident(name)?;
        }
        ensure!(
            self.key_column != self.tick_column
                && self.key_column != layout.column
                && self.tick_column != layout.column,
            "key, value and tick must be distinct"
        );
        for name in [&self.history, &self.candidate, &self.ledger]
            .into_iter()
            .chain(self.published.as_ref())
        {
            table(name)?;
        }
        if let Some(control) = &self.ledger_guard {
            table(&control.manifest)?;
            ensure!(
                control.version > 0
                    && ![&self.ledger, &self.candidate, &self.history].contains(&&control.manifest)
                    && self.published.as_ref() != Some(&control.manifest)
                    && ![&self.key_column, &self.tick_column, &layout.column]
                        .iter()
                        .any(|c| c.as_str() == "sketchy_version"),
                "require a separate ledger close relation, positive version and reserved sketchy_version column"
            );
        }
        ensure!(
            self.contract.limits.get("duplicate_keys") == Some(&0)
                && self.contract.limits.get("unit_mismatches") == Some(&0),
            "require zero duplicate_keys and unit_mismatches"
        );
        ensure!(
            self.contract.limits.keys().all(|n| matches!(
                n.as_str(),
                "duplicate_keys" | "unit_mismatches" | "dbt_build"
            )),
            "unrecognized PostgreSQL check"
        );
        ensure!(
            self.contract.limits.get("dbt_build").copied() == dbt.map(|_| 0),
            "dbt evidence must match the contract"
        );
        if let Some(p) = dbt {
            ensure!(
                p.database == self.database
                    && self.candidate == format!("{}.{}", p.schema, p.alias),
                "dbt policy targets a different relation"
            );
        }
        ensure!(
            self.ledger != self.candidate
                && self.ledger != self.history
                && self.history != self.candidate
                && self.published.as_ref().is_none_or(|p| p != &self.candidate
                    && p != &self.history
                    && p != &self.ledger),
            "expected separate control relations"
        );
        ensure!(
            (self.contract.mode == Mode::Replace) == self.published.is_some()
                && self.published.is_some() == self.published_rows.is_some(),
            "published relation required only in replace mode"
        );
        ensure!(
            (1..=256).contains(&self.training.len())
                && self.training.windows(2).all(|p| p[0].tick < p[1].tick)
                && self.training.last().is_some_and(|h| h.tick < self.tick)
                && self.tick <= i64::MAX as u64,
            "invalid training ticks"
        );
        if let Some(pin) = &self.approved_reference_digest {
            ensure!(
                pin.len() == 64
                    && pin
                        .bytes()
                        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "approved_reference_digest must contain 64 lowercase hex characters"
            );
        }
        ensure!(
            self.expected_rows <= 100_000,
            "key/value pilot draft limit is 100000 rows"
        );
        Ok(())
    }

    /// Approved collector inputs are distinct from per-execution evidence.
    /// The publisher validates the candidate digest and revision separately.
    pub fn policy_digest(&self, policy: Option<&dbt::Contract>) -> Result<String> {
        self.validate(policy)?;
        let dbt = policy.map(|p| {
            let mut tests = p.tests.clone();
            tests.sort();
            json!({"model":p.model,"tests":tests,"database":p.database,"schema":p.schema,
            "alias":p.alias,"compiled_sha256":p.compiled_sha256})
        });
        // A rolling policy can move forward. Selecting different history for
        // the same draft requires a new approval, even on the same relation.
        let lags: Vec<_> = self.training.iter().map(|h| self.tick - h.tick).collect();
        let base = crate::wap::digest((
            "sketchy-pg-policy-v2",
            &self.contract,
            &self.database,
            &self.role,
            &self.ledger,
            &self.history,
            lags,
            &self.approved_reference_digest,
            &self.published,
            &self.key_column,
            &self.tick_column,
            dbt,
        ))?;
        match &self.ledger_guard {
            Some(g) => crate::wap::digest(("sketchy-pg-guarded-policy-v1", base, g)),
            None => Ok(base),
        }
    }

    /// One source snapshot, plus a hard wall time limit covering all statements.
    pub async fn run(self, dsn: &str, review: Option<dbt::Review>) -> Result<Value> {
        let policy_digest = self.policy_digest(review.as_ref().map(|r| &r.policy))?;
        let dbt = review.as_ref().map(|r| r.run()).transpose()?;
        let cfg = connection(dsn)?;
        tokio::time::timeout(
            Duration::from_secs(90),
            self.execute(cfg, dbt, policy_digest),
        )
        .await
        .context("audit exceeded 90 seconds")?
    }

    async fn execute(
        self,
        cfg: Config,
        mut dbt: Option<dbt::Report>,
        policy_digest: String,
    ) -> Result<Value> {
        let tls = if cfg.get_ssl_mode() == SslMode::Disable {
            MakeRustlsConnect::with_webpki_roots()
        } else {
            MakeRustlsConnect::with_native_certs()
                .map_err(|_| anyhow::anyhow!("could not load trusted roots"))?
                .0
        };
        let (mut client, conn) = cfg.connect(tls).await.map_err(|_| {
            anyhow::anyhow!("PostgreSQL connection failed, check host, credentials and TLS")
        })?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let tx = client
            .build_transaction()
            .isolation_level(IsolationLevel::RepeatableRead)
            .read_only(true)
            .start()
            .await?;
        tx.batch_execute("SET LOCAL search_path = pg_catalog, pg_temp; SET LOCAL row_security = off;
            SET LOCAL lock_timeout = '2s'; SET LOCAL statement_timeout = '15s'; SET LOCAL idle_in_transaction_session_timeout = '20s'").await?;
        let context=tx.query_one("SELECT current_database()::text, current_user::text, current_setting('transaction_read_only'), current_setting('transaction_isolation')",&[]).await?;
        ensure!(
            context.get::<_, &str>(0) == self.database && context.get::<_, &str>(1) == self.role,
            "unexpected database or role"
        );
        ensure!(
            context.get::<_, &str>(2) == "on" && context.get::<_, &str>(3) == "repeatable read",
            "unverified transaction settings"
        );
        let p = &self.contract.fields[0].policy;
        let key = ident(&self.key_column)?;
        let value = ident(&p.layout.column)?;
        let t = ident(&self.tick_column)?;
        let tick = self.tick;
        let draft = table(&self.candidate)?;
        let ledger = table(&self.ledger)?;
        if dbt.is_some() {
            let row=tx.query_one("SELECT relkind::text,relpersistence::text FROM pg_class WHERE oid=to_regclass($1)",&[&draft]).await?;
            ensure!(
                row.get::<_, &str>(0) == "r" && row.get::<_, &str>(1) == "p",
                "dbt draft must be a permanent ordinary table"
            );
            let all = tx
                .prepare(&format!("SELECT * FROM {draft} LIMIT 0"))
                .await?;
            ensure!(
                all.columns().len() == 3,
                "dbt draft must contain exactly key, tick and value columns"
            );
        }
        for name in [&self.candidate, &self.ledger, &self.history]
            .into_iter()
            .chain(self.published.as_ref())
        {
            let fields = if name == &self.candidate || name == &self.ledger {
                format!("{t},{key},{value}")
            } else {
                format!("{t},{value}")
            };
            let stmt = tx
                .prepare(&format!("SELECT {fields} FROM {} LIMIT 0", table(name)?))
                .await?;
            ensure!(
                stmt.columns()
                    .iter()
                    .all(|c| matches!(*c.type_(), Type::INT2 | Type::INT4 | Type::INT8)),
                "integer columns required"
            );
        }
        let scope = tx
            .query_one(
                &format!(
                    "SELECT count(*), count(*) FILTER (WHERE {t} IS DISTINCT FROM {tick}),
            count(*) FILTER (WHERE {value} NOT BETWEEN -9007199254740992 AND 9007199254740992)
            FROM {draft}"
                ),
                &[],
            )
            .await?;
        ensure!(
            scope.get::<_, i64>(0) <= 100_000 && scope.get::<_, i64>(1) == 0,
            "draft too large or contains other ticks"
        );
        ensure!(
            scope.get::<_, i64>(2) == 0,
            "value outside exact profile range"
        );
        if let Some(report) = dbt.as_mut()
            && report
                .model_rows
                .is_some_and(|n| n != scope.get::<_, i64>(0) as u64)
        {
            report
                .holds
                .push("dbt model row count disagrees with the sealed draft".into());
            if report.verdict == "pass" {
                report.verdict = "hold";
            }
        }
        let (duplicates, disagreements, ledger_rows, digest, differences) = {
            // Pre-aggregate both sides to avoid many-to-many expansion on duplicate keys.
            let q=format!("WITH d AS (
                SELECT {key} k, min({value}) v, count(*) n FROM {draft} GROUP BY 1
            ), l AS (
                SELECT {key} k, min({value}) v, count(*) n FROM {ledger} WHERE {t}={tick} GROUP BY 1
            )
            SELECT COALESCE(sum(CASE WHEN d.k IS NULL THEN d.n ELSE d.n - 1 END),0)::bigint,
                count(*) FILTER (WHERE d.k IS NULL OR l.k IS NULL OR d.n<>1 OR l.n<>1 OR d.v IS DISTINCT FROM l.v),
                COALESCE(sum(l.n),0)::bigint,
                (SELECT encode(sha256(convert_to(COALESCE(jsonb_agg(jsonb_build_object('{}',{key},'{}',{value}) ORDER BY {key},{value}), '[]'::jsonb)::text,'UTF8')),'hex') FROM {draft}),
                count(*) FILTER (WHERE d.k IS NULL AND l.k IS NULL),
                count(*) FILTER (WHERE d.k IS NULL AND l.k IS NOT NULL),
                count(*) FILTER (WHERE d.k IS NOT NULL AND l.k IS NULL),
                count(*) FILTER (WHERE d.k IS NOT NULL AND l.k IS NOT NULL AND (d.n<>1 OR l.n<>1)),
                count(*) FILTER (WHERE d.n=1 AND l.n=1 AND (d.v IS NULL)<>(l.v IS NULL)),
                count(*) FILTER (WHERE d.n=1 AND l.n=1 AND d.v<>l.v),
                COALESCE(sum(d.v::numeric-l.v::numeric) FILTER (WHERE d.n=1 AND l.n=1 AND d.v<>l.v),0)::text,
                COALESCE(sum(abs(d.v::numeric-l.v::numeric)) FILTER (WHERE d.n=1 AND l.n=1 AND d.v<>l.v),0)::text
            FROM d FULL JOIN l ON d.k=l.k",self.key_column,p.layout.column);
            let row = tx.query_one(&q, &[]).await?;
            let differences = Differences {
                null_key_groups: unsigned(&row, 4)?,
                missing_from_draft: unsigned(&row, 5)?,
                extra_in_draft: unsigned(&row, 6)?,
                ambiguous_keys: unsigned(&row, 7)?,
                null_disagreements: unsigned(&row, 8)?,
                wrong_values: unsigned(&row, 9)?,
                net_change: row.try_get(10)?,
                absolute_change: row.try_get(11)?,
            };
            let disagreements = unsigned(&row, 1)?;
            ensure!(
                disagreements
                    == differences.null_key_groups
                        + differences.missing_from_draft
                        + differences.extra_in_draft
                        + differences.ambiguous_keys
                        + differences.null_disagreements
                        + differences.wrong_values,
                "inconsistent ledger totals"
            );
            (
                unsigned(&row, 0)?,
                disagreements,
                unsigned(&row, 2)?,
                row.try_get::<_, String>(3)?,
                differences,
            )
        };
        let candidate = profile(
            &tx,
            p,
            &self.tick_column,
            &self.candidate,
            tick,
            self.complete,
        )
        .await?;
        let published = match (&self.published, self.published_rows) {
            (Some(relation), Some(expected_rows)) => {
                let source = [History {
                    tick,
                    expected_rows,
                }];
                collect_history(&tx, p, &self.tick_column, relation, &source)
                    .await?
                    .pop()
            }
            _ => None,
        };
        let history =
            collect_history(&tx, p, &self.tick_column, &self.history, &self.training).await?;
        let reference_digest =
            crate::wap::digest(("sketchy-pg-reference-v1", &history, &published))?;
        let reference_matches = self
            .approved_reference_digest
            .as_ref()
            .map(|v| v == &reference_digest);
        let control = match &self.ledger_guard {
            Some(g) => Some(g.inspect(&tx, &self.ledger, &t, tick, ledger_rows).await?),
            None => None,
        };
        tx.rollback().await?;
        let mut checks = BTreeMap::from([
            ("duplicate_keys".into(), duplicates),
            ("unit_mismatches".into(), disagreements),
        ]);
        let pending = control.as_ref().and_then(|g| g.reason);
        if pending.is_some() {
            checks.remove("unit_mismatches");
        }
        if let Some(report) = &dbt {
            match report.verdict {
                "pass" => {
                    checks.insert("dbt_build".into(), 0);
                }
                "reject" => {
                    checks.insert("dbt_build".into(), 1);
                }
                _ => {}
            }
        }
        let profiles = BTreeMap::from([(
            p.series.clone(),
            EvidenceSet {
                history,
                published,
                candidate,
            },
        )]);
        let audit = Audit {
            reconciliation: None,
            revision: Revision {
                dataset: self.dataset,
                scope: self.scope,
                base_revision: self.base_revision,
                base_generation: self.base_generation,
                candidate_revision: self.candidate_revision,
                candidate_digest: digest,
            },
            contract: self.contract,
            tick,
            expected_rows: self.expected_rows,
            expected_partitions: None,
            partition_rows: None,
            checks,
            profiles,
        };
        let mut scoped = audit.run()?;
        if reference_matches == Some(false) {
            scoped
                .holds
                .push("comparison profiles differ from the approved reference".into());
            if scoped.verdict == "pass" {
                scoped.verdict = "hold";
            }
        }
        scoped.identity.policy_digest = policy_digest;
        scoped.audit_id = crate::wap::digest((
            "sketchy-pg-audit-v3",
            &scoped.audit_id,
            scoped.verdict,
            &reference_digest,
            &scoped.identity,
            &self.candidate,
            self.attempt_id,
            ledger_rows,
            &differences,
            dbt.as_ref().map(|r| &r.review_id),
        ))?;
        if let Some(status) = &control {
            if let Some(reason) = pending {
                for hold in &mut scoped.holds {
                    if hold == "missing check unit_mismatches" {
                        *hold = format!("unit_mismatches pending — {reason}");
                    }
                }
            }
            scoped.audit_id =
                crate::wap::digest(("sketchy-pg-guarded-audit-v1", &scoped.audit_id, status))?;
        }
        let mut receipt = serde_json::to_value(scoped)?;
        receipt["collection"] = json!({"attempt_id":self.attempt_id,"database":self.database,"role":self.role,"relation":self.candidate,"ledger_rows":ledger_rows,"ledger":self.ledger,"history":self.history,"published":self.published,
            "training":self.training, "reference_digest":reference_digest, "reference_matches":reference_matches,
            "checks":audit.checks,"differences":differences,"read_only":true,"dbt":dbt});
        if let Some(status) = control {
            receipt["collection"]["ledger_status"] = serde_json::to_value(status)?;
        }
        Ok(receipt)
    }
}
fn unsigned(row: &tokio_postgres::Row, index: usize) -> Result<u64> {
    Ok(u64::try_from(row.try_get::<_, i64>(index)?)?)
}
async fn profile(
    tx: &Transaction<'_>,
    policy: &Policy,
    tick_column: &str,
    relation: &str,
    tick: u64,
    complete: bool,
) -> Result<Window> {
    let plan = Plan {
        dialect: Dialect::Postgres,
        relation: relation.to_owned(),
        tick_column: tick_column.to_owned(),
        snapshot_id: None,
    };
    let sql = plan.query(policy, tick)?;
    // The draft-wide scope check has already validated every integer here.
    let row = tx
        .query_one(&sql, &[])
        .await
        .context("profile query failed")?;
    let values = (0..row.len())
        .map(|i| unsigned(&row, i))
        .collect::<Result<Vec<_>>>()?;
    let mut window = plan.decode(policy, tick, &values)?;
    window.complete = complete;
    Ok(window)
}

/// Batch historical ticks on the same read-only snapshot. No raw values
/// cross the connection. Sparse ticks and unoccupied cells are reconstructed
/// from the independent manifest only after range and cardinality checks.
async fn collect_history(
    tx: &Transaction<'_>,
    policy: &Policy,
    tick_column: &str,
    relation: &str,
    manifest: &[History],
) -> Result<Vec<Window>> {
    let t = ident(tick_column)?;
    let x = ident(&policy.layout.column)?;
    let table = table(relation)?;
    let cuts = policy
        .layout
        .cuts
        .iter()
        .map(|v| format!("'{v:e}'"))
        .collect::<Vec<_>>()
        .join(",");
    let mut history = Vec::with_capacity(manifest.len());
    // Keep the largest intermediate result below 17k counters, even on
    // wide layouts. Cap each query independently under the statement timeout.
    for chunk in manifest.chunks(16) {
        let requested = chunk
            .iter()
            .map(|h| h.tick.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT {t}::bigint,CASE
           WHEN {x} IS NULL THEN -1
           WHEN {x} NOT BETWEEN -9007199254740992 AND 9007199254740992 THEN -2
           ELSE pg_catalog.width_bucket({x}::double precision,ARRAY[{cuts}]::double precision[])
           END, count(*)
           FROM {table} WHERE {t} IN ({requested})
           GROUP BY 1,2"
        );
        let mut counts = vec![crate::Counts::empty(&policy.layout); chunk.len()];
        for row in tx
            .query(&sql, &[])
            .await
            .context("historical profiles failed")?
        {
            let tick = unsigned(&row, 0)?;
            let index = chunk
                .binary_search_by_key(&tick, |h| h.tick)
                .ok()
                .context("unexpected history tick")?;
            let bucket = row.try_get::<_, i32>(1)?;
            let cell = match bucket {
                -2 => bail!("value outside exact profile range at tick {tick}"),
                -1 => &mut counts[index].nulls,
                _ => counts[index]
                    .bins
                    .get_mut(usize::try_from(bucket)?)
                    .context("unexpected bucket")?,
            };
            let n = unsigned(&row, 2)?;
            ensure!(*cell == 0 && n > 0, "malformed history group");
            *cell = n;
        }
        for (h, profile) in chunk.iter().zip(counts) {
            profile.validate(&policy.layout)?;
            ensure!(
                profile.rows() == h.expected_rows,
                "reference count disagrees with manifest at tick {}",
                h.tick
            );
            history.push(Window {
                series: policy.series.clone(),
                layout: policy.layout.clone(),
                tick: h.tick,
                complete: true,
                counts: profile,
            });
        }
    }
    Ok(history)
}
