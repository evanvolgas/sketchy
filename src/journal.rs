//! Local transactional record of proposed interruptions. No network delivery.
//! Trusted CLI records facts. Server queries are read-only at a fixed path.
use crate::{
    alerts::{Preview, State, observation_mode},
    wap::digest,
};
use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OpenFlags as Flags, OptionalExtension, TransactionBehavior, params};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs::OpenOptions, path::Path, time::Duration};

const APP_ID: i64 = 0x534B5931; // SKY1
fn check_version(c: &Connection) -> Result<()> {
    let app: i64 = c.query_row("PRAGMA application_id", [], |r| r.get(0))?;
    let version: i64 = c.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    ensure!(app == APP_ID && version == 1, "unsupported Sketchy journal");
    Ok(())
}
pub(crate) fn connect(path: &Path, write: bool) -> Result<Connection> {
    ensure!(
        path.is_absolute() || path.file_name().is_some(),
        "specify a database file"
    );
    // SQLite may interpret special names and URIs even after the file
    // check, acknowledging writes to memory or a different database.
    ensure!(
        path.as_os_str() != ":memory:"
            && !path.as_os_str().as_encoded_bytes().starts_with(b"file:"),
        "use a persistent database path, not a SQLite URI or in-memory database"
    );
    if write {
        let mut file = OpenOptions::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            file.mode(0o600);
        }
        if let Err(e) = file.write(true).create_new(true).open(path)
            && e.kind() != std::io::ErrorKind::AlreadyExists
        {
            return Err(e.into());
        }
    }
    ensure!(
        path.symlink_metadata()?.is_file(),
        "journal must be a regular file"
    );
    let mut conn = Connection::open_with_flags(
        std::path::absolute(path)?,
        Flags::SQLITE_OPEN_NO_MUTEX
            | if write {
                Flags::SQLITE_OPEN_READ_WRITE
            } else {
                Flags::SQLITE_OPEN_READ_ONLY
            },
    )?;
    conn.busy_timeout(Duration::from_secs(5))?;
    conn.execute_batch("PRAGMA trusted_schema=OFF; PRAGMA foreign_keys=ON;")?;
    if write {
        conn.execute_batch("PRAGMA synchronous=FULL;")?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let empty: bool =
            tx.query_row("SELECT NOT EXISTS(SELECT 1 FROM sqlite_schema)", [], |r| {
                r.get(0)
            })?;
        if empty
            && tx.query_row("PRAGMA application_id", [], |r| r.get::<_, i64>(0))? == 0
            && tx.query_row("PRAGMA user_version", [], |r| r.get::<_, i64>(0))? == 0
        {
            tx.pragma_update(None, "application_id", APP_ID)?;
            tx.execute_batch("PRAGMA user_version=1;
                CREATE TABLE streams(name TEXT PRIMARY KEY,policy TEXT NOT NULL,state TEXT NOT NULL) STRICT;
                CREATE TABLE ticks(name TEXT REFERENCES streams(name),tick INTEGER NOT NULL,
                  fingerprint TEXT NOT NULL, observation TEXT NOT NULL, event TEXT,
                  PRIMARY KEY(name,tick)) STRICT;
                CREATE INDEX transitions ON ticks(name,tick) WHERE event IS NOT NULL;")?;
        }
        check_version(&tx)?;
        tx.commit()?;
    } else {
        conn.execute_batch("PRAGMA query_only=ON;")?;
        check_version(&conn)?;
    }
    Ok(conn)
}
pub(crate) fn validate_name(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty()
            && name.len() <= 128
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
        "expected a short schedule name"
    );
    Ok(())
}
pub fn record(path: &Path, name: &str, preview: Preview) -> Result<Value> {
    validate_name(name)?;
    preview.validate()?;
    ensure!(
        preview.observations.len() <= 10000
            && preview
                .observations
                .windows(2)
                .all(|w| w[0].tick < w[1].tick),
        "use ordered batches up to 10000 ticks"
    );
    let mut policy = json!({"owner":preview.owner,"dataset":preview.dataset,"last_good_tick":preview.last_good_tick,
        "warn_after_ticks":preview.warn_after_ticks,"page_after_ticks":preview.page_after_ticks});
    if let Some(scope) = &preview.scope {
        policy["scope"] = json!(scope);
    }
    // Omit the default so pre-existing schedules retain their event IDs.
    if preview.recovery_ticks != 1 {
        policy["recovery_ticks"] = json!(preview.recovery_ticks);
    }
    let mut db = connect(path, true)?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let mut state = preview.initial();
    tx.execute(
        "INSERT INTO streams VALUES(?1,?2,?3) ON CONFLICT(name) DO NOTHING",
        params![name, policy.to_string(), serde_json::to_string(&state)?],
    )?;
    let (saved, cursor): (String, String) = tx.query_row(
        "SELECT policy,state FROM streams WHERE name=?1",
        [name],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    ensure!(
        serde_json::from_str::<Value>(&saved)? == policy,
        "schedule policy changed, use a new name"
    );
    state = serde_json::from_str(&cursor)?;
    let mut duplicates = 0;
    let mut events = vec![];
    for obs in &preview.observations {
        let tick = i64::try_from(obs.tick)?;
        let fingerprint = digest(obs)?;
        if obs.tick <= state.tick {
            let prior: Option<String> = tx
                .query_row(
                    "SELECT fingerprint FROM ticks WHERE name=?1 AND tick=?2",
                    params![name, tick],
                    |r| r.get(0),
                )
                .optional()?;
            ensure!(
                prior.as_ref() == Some(&fingerprint),
                "conflicting or unavailable tick {tick}"
            );
            duplicates += 1;
            continue;
        }
        let event = if let Some(e) = preview.advance(&mut state, obs)? {
            let event_id = digest((
                "sketchy-event-v1",
                name,
                &policy,
                e.episode_start,
                e.route,
                tick,
            ))?;
            let mut value = serde_json::to_value(e)?;
            value["event_id"] = json!(event_id);
            value["audit_id"] = json!(obs.audit_id);
            let text = value.to_string();
            events.push(value);
            Some(text)
        } else {
            None
        };
        tx.execute(
            "INSERT INTO ticks VALUES (?1,?2,?3,?4,?5)",
            params![name, tick, fingerprint, serde_json::to_string(obs)?, event],
        )?;
    }
    tx.execute(
        "UPDATE streams SET state=?1 WHERE name=?2",
        params![serde_json::to_string(&state)?, name],
    )?;
    tx.commit()?;
    Ok(
        json!({"name":name,"dry_run":true,"observation_mode":observation_mode(preview.scope.is_some()),
            "state":state,"written":preview.observations.len()-duplicates,"duplicates":duplicates,"events":events}),
    )
}

#[derive(Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Query {
    pub name: String,
    /// Exclusive pagination cursor. Starts at zero.
    #[serde(default)]
    pub after_tick: u64,
    /// Return at most this many rows. Defaults to 50, maximum 200.
    pub limit: Option<u16>,
    /// Include quiet observations too. Defaults to false.
    #[serde(default)]
    pub all_ticks: bool,
}
impl Query {
    pub fn read(self, path: &Path) -> Result<Value> {
        validate_name(&self.name)?;
        let limit = self.limit.unwrap_or(50);
        ensure!(
            (1..=200).contains(&limit),
            "expected limit between 1 and 200"
        );
        let mut db = connect(path, false)?;
        let tx = db.transaction()?;
        let (policy, state): (String, String) = tx
            .query_row(
                "SELECT policy,state FROM streams WHERE name=?1",
                [&self.name],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?
            .context("unknown schedule")?;
        let state: State = serde_json::from_str(&state)?;
        let mut items = vec![];
        let sql = if self.all_ticks {
            "SELECT tick,observation,event FROM ticks WHERE name=?1 AND tick>?2 ORDER BY tick LIMIT ?3"
        } else {
            "SELECT tick,observation,event FROM ticks WHERE name=?1 AND tick>?2 AND event IS NOT NULL ORDER BY tick LIMIT ?3"
        };
        let mut stmt = tx.prepare(sql)?;
        let mut cursor = stmt.query(params![
            self.name,
            i64::try_from(self.after_tick)?,
            limit + 1
        ])?;
        while let Some(row) = cursor.next()? {
            let observation = serde_json::from_str::<Value>(&row.get::<_, String>(1)?)?;
            let event = row
                .get::<_, Option<String>>(2)?
                .map(|s| serde_json::from_str::<Value>(&s))
                .transpose()?;
            items
                .push(json!({"tick":row.get::<_,i64>(0)?,"observation":observation,"event":event}));
        }
        let more = items.len() > usize::from(limit);
        if more {
            items.pop();
        }
        let next = if more {
            items.last().unwrap()["tick"].clone()
        } else {
            json!(state.tick)
        };
        let policy: Value = serde_json::from_str(&policy)?;
        Ok(
            json!({"name":self.name,"dry_run":true,"observation_mode":observation_mode(policy.get("scope").is_some()),
            "policy":policy,"state":state,"items":items,"more":more,"after_tick":next}),
        )
    }
}
