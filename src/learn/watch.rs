//! A trusted local job owns the write path. Readers can score a historical
//! interval against its original decisions without mutating the checkpoint.
use super::{
    Shadow,
    replay::{Entry, Feedback},
    shadow::Reference,
};
use crate::{
    Policy, Window,
    calibration::{Costs, Interval},
    journal::{connect, validate_name},
    wap::digest,
};
use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Budget {
    budget_ticks: u64,
    max_false_opens: usize,
    max_misses: usize,
}

#[derive(Deserialize, Serialize)]
struct Model {
    policy: Policy,
    reference: Reference,
    budget: Budget,
    costs: Costs,
}

fn load(db: &Connection, name: &str) -> Result<(u64, Model)> {
    let (origin, model): (i64, String) = db
        .query_row(
            "SELECT origin, model FROM watches WHERE name=?1",
            [name],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?
        .context("unknown watch")?;
    Ok((u64::try_from(origin)?, serde_json::from_str(&model)?))
}

pub fn init(path: &Path, name: &str, fit: Value) -> Result<Value> {
    validate_name(name)?;
    ensure!(
        fit["shadow_only"] == true
            && fit["status"] == "shadow"
            && fit["blockers"].as_array().is_some_and(Vec::is_empty)
            && fit["through_tick"] == fit["reference"]["through_tick"],
        "expected a successful learn report"
    );
    let period = fit["period"].as_u64().context("missing fitted period")?;
    let model: Model = serde_json::from_value(fit)?;
    ensure!(model.policy.period == period, "inconsistent fitted period");
    super::validate_budget(model.budget.budget_ticks, model.costs)?;
    model.reference.restore(&model.policy)?;
    let origin = model.reference.through_tick;
    ensure!(
        origin < i64::MAX as u64,
        "watch requires signed SQLite ticks"
    );
    let id = digest(("watch-v1", &model))?;
    let mut db = connect(path, true)?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS watches(
            name TEXT PRIMARY KEY, origin INTEGER NOT NULL, fit_id TEXT NOT NULL, model TEXT NOT NULL
        ) STRICT;
        CREATE TABLE IF NOT EXISTS watch_ticks(
            name TEXT REFERENCES watches(name),tick INTEGER NOT NULL,
            fingerprint TEXT NOT NULL, entry TEXT NOT NULL,PRIMARY KEY(name,tick)
        ) STRICT;")?;
    tx.execute(
        "INSERT INTO watches VALUES(?1,?2,?3,?4) ON CONFLICT(name) DO NOTHING",
        params![
            name,
            i64::try_from(origin)?,
            id,
            serde_json::to_string(&model)?
        ],
    )?;
    let saved: String = tx.query_row("SELECT fit_id FROM watches WHERE name=?1", [name], |r| {
        r.get(0)
    })?;
    ensure!(id == saved, "different fit, use a new watch name");
    let (_, current) = load(&tx, name)?;
    tx.commit()?;
    Ok(
        json!({"name":name,"shadow_only":true,"through_tick":current.reference.through_tick,"fit_id":id}),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Batch {
    windows: Vec<Window>,
}

impl Batch {
    pub fn append(self, path: &Path, name: &str) -> Result<Value> {
        validate_name(name)?;
        let mut windows = self.windows;
        ensure!(
            (1..=2048).contains(&windows.len())
                && windows
                    .windows(2)
                    .all(|p| p[0].tick.checked_add(1) == Some(p[1].tick)),
            "provide 1..2048 consecutive windows"
        );
        ensure!(
            windows.last().unwrap().tick <= i64::MAX as u64,
            "watch requires signed SQLite ticks"
        );
        ensure!(path.is_file(), "initialize the watch first");
        let mut db = connect(path, true)?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let (_, mut model) = load(&tx, name)?;
        let through = model.reference.through_tick;
        ensure!(
            windows.len() * model.policy.layout.width() <= 100_000,
            "watch exceeds 100000 histogram cells"
        );
        // Retry checks and scoring share the same locked cursor. A concurrent
        // writer cannot slip in between reading and advancing the checkpoint.
        let seen = windows.partition_point(|w| w.tick <= through);
        let ids = windows.iter().map(digest).collect::<Result<Vec<_>>>()?;
        {
            let mut lookup =
                tx.prepare("SELECT fingerprint FROM watch_ticks WHERE name=?1 AND tick=?2")?;
            for (w, id) in windows.iter().zip(&ids).take(seen) {
                let prev: Option<String> = lookup
                    .query_row(params![name, i64::try_from(w.tick)?], |r| r.get(0))
                    .optional()?;
                ensure!(
                    prev.as_ref() == Some(id),
                    "conflicting retry or pre-watch tick {}",
                    w.tick
                );
            }
        }
        windows.drain(..seen);
        let mut entries = Vec::new();
        let mut openings = 0;
        if !windows.is_empty() {
            let scored = Shadow {
                policy: model.policy.clone(),
                reference: model.reference,
                windows,
                feedback: None,
            }
            .score()?;
            model.reference = scored.next_reference;
            openings = scored.openings;
            let mut insert = tx.prepare("INSERT INTO watch_ticks VALUES(?1,?2,?3,?4)")?;
            for (d, id) in scored.decisions.iter().zip(&ids[seen..]) {
                let entry = Entry::from(d);
                insert.execute(params![
                    name,
                    i64::try_from(entry.tick)?,
                    id,
                    serde_json::to_string(&entry)?
                ])?;
                entries.push(entry);
            }
            tx.execute(
                "UPDATE watches SET model=?1 WHERE name=?2",
                params![serde_json::to_string(&model)?, name],
            )?;
        }
        tx.commit()?;
        Ok(
            json!({"name":name,"shadow_only":true,"through_tick":model.reference.through_tick,
                  "inserted":entries.len(),"replayed":seen,"openings":openings,"entries":entries}),
        )
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Query {
    name: String,
    /// Candidate watch on the same input. Requires incidents and both endpoints.
    compare_to: Option<String>,
    /// Omit both endpoints for the latest 30 recorded ticks.
    first: Option<u64>,
    /// Inclusive. Read at most 2048 consecutive recorded ticks.
    last: Option<u64>,
    /// Fully reviewed interval, including quiet ticks. Requires explicit endpoints.
    incidents: Option<Vec<Interval>>,
}

impl Query {
    pub fn read(self, path: &Path) -> Result<Value> {
        validate_name(&self.name)?;
        let mut db = connect(path, false)?;
        let tx = db.transaction()?;
        let (origin, model) = load(&tx, &self.name)?;
        model.reference.restore(&model.policy)?;
        let through = model.reference.through_tick;
        let (first, last) = match (self.first, self.last) {
            (None, None) if self.incidents.is_none() => {
                ((origin + 1).max(through.saturating_sub(29)), through)
            }
            (Some(a), Some(b)) if origin < a && a <= b && b <= through && b - a < 2048 => (a, b),
            _ => anyhow::bail!("use an explicit recorded range of 1..2048 ticks for review"),
        };
        let (entries, fingerprints) = range(&tx, &self.name, first, last)?;
        ensure!(
            self.compare_to.is_none() || self.incidents.is_some(),
            "watch comparison requires reviewed incidents"
        );
        let mut result = json!({"name":self.name,"series":model.policy.series,"shadow_only":true,"through_tick":through,
            "origin":origin,"budget":model.budget,"costs":model.costs,"entries":entries});
        if let Some(incidents) = self.incidents {
            let feedback = Feedback {
                incidents,
                budget_ticks: model.budget.budget_ticks,
                max_false_opens: model.budget.max_false_opens,
                max_misses: model.budget.max_misses,
                costs: model.costs,
            };
            if let Some(other) = self.compare_to {
                validate_name(&other)?;
                ensure!(self.name != other, "choose a different candidate watch");
                let (_, candidate) = load(&tx, &other)?;
                candidate.reference.restore(&candidate.policy)?;
                let (alternate, ids) = range(&tx, &other, first, last)?;
                ensure!(
                    ids == fingerprints,
                    "watch inputs differ in the requested interval"
                );
                let mut trial = super::trial::compare(
                    &feedback,
                    &model.policy,
                    &entries,
                    &candidate.policy,
                    &alternate,
                )?;
                trial["name"] = json!(self.name);
                trial["compare_to"] = json!(other);
                return Ok(trial);
            }
            result["review"] = json!(feedback.review(&model.policy, &entries)?);
        }
        Ok(result)
    }
}

fn range(db: &Connection, name: &str, first: u64, last: u64) -> Result<(Vec<Entry>, Vec<String>)> {
    let mut stmt = db.prepare(
        "SELECT entry,fingerprint FROM watch_ticks WHERE name=?1 AND tick BETWEEN ?2 AND ?3 ORDER BY tick",
    )?;
    let mut cursor = stmt.query(params![name, i64::try_from(first)?, i64::try_from(last)?])?;
    let mut entries = Vec::new();
    let mut fingerprints = Vec::new();
    while let Some(row) = cursor.next()? {
        let entry: Entry = serde_json::from_str(&row.get::<_, String>(0)?)?;
        ensure!(
            entry.tick == first + entries.len() as u64,
            "watch tick mismatch"
        );
        entries.push(entry);
        fingerprints.push(row.get(1)?);
    }
    ensure!(
        entries.len() as u64 == last + 1 - first,
        "watch history incomplete"
    );
    Ok((entries, fingerprints))
}
