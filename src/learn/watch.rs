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
    stream::{Aggregator, Cursor, Frame, Payload},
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stream: Option<SavedStream>,
}

#[derive(Deserialize, Serialize)]
struct SavedStream {
    cursor: Cursor,
    last_batch: String,
}

// Bind the full cursor and fit settings as well as the reference. An old
// writer that cannot read the envelope must never drop a pending stream.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    state: Model,
    checksum: String,
}

impl Model {
    fn checksum(&self, name: &str, origin: u64) -> Result<String> {
        digest(("watch-checkpoint-v1", name, origin, self))
    }
    fn encode(&self, name: &str, origin: u64) -> Result<String> {
        Ok(serde_json::to_string(
            &json!({"state":self,"checksum":self.checksum(name,origin)?}),
        )?)
    }

    fn progress(&self, result: &mut Value) {
        if let Some(s) = &self.stream {
            result["stream"] = s.cursor.progress();
        }
    }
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
    let origin = u64::try_from(origin)?;
    let Checkpoint { state, checksum } = serde_json::from_str(&model)?;
    ensure!(
        state.checksum(name, origin)? == checksum,
        "watch checkpoint changed"
    );
    state.reference.restore(&state.policy)?;
    Ok((origin, state))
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
    ensure!(model.stream.is_none(), "initialize with a fresh fit");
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
            model.encode(name, origin)?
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

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Frames {
    partitions: usize,
    frames: Vec<Frame>,
}

impl Frames {
    pub fn ingest(self, path: &Path, name: &str) -> Result<Value> {
        write(path, name, Input::Frames(self))
    }

    fn aggregate(mut self, model: &mut Model) -> Result<(Vec<Window>, usize)> {
        ensure!(
            (1..=2048).contains(&self.frames.len())
                && self
                    .frames
                    .iter()
                    .map(|f| match &f.payload {
                        Payload::Batch(c) => c.bins.len(),
                        _ => 0,
                    })
                    .sum::<usize>()
                    <= 100_000,
            "provide 1..2048 frames with at most 100000 input bins"
        );
        for frame in &mut self.frames {
            frame.layout.normalize_zeros();
        }
        // Consumer restarts may interleave partitions differently. Hash
        // the same logical envelopes in stable per-partition order, but
        // process fresh input in arrival order to enforce the skew bound.
        let mut canonical = self.frames.iter().collect::<Vec<_>>();
        canonical.sort_by_key(|f| f.partition);
        let id = digest((self.partitions, canonical))?;
        let first = model.reference.through_tick + 1;
        let previous = model.stream.as_ref().map(|s| s.last_batch.clone());
        let mut engine = match model.stream.take() {
            Some(saved) if saved.last_batch == id => {
                model.stream = Some(saved);
                return Ok((vec![], 0));
            }
            Some(saved) => saved.cursor.resume(&model.policy, self.partitions, first)?,
            None => Aggregator::start(model.policy.clone(), self.partitions, first)?,
        };
        let prior = engine.cursor.accepted();
        let mut windows = vec![];
        for (i, frame) in self.frames.into_iter().enumerate() {
            ensure!(
                frame.tick <= i64::MAX as u64,
                "watch requires signed SQLite ticks"
            );
            if let Some(window) = engine
                .accept(frame)
                .with_context(|| format!("frame {}", i + 1))?
            {
                windows.push(window);
            }
        }
        let accepted = usize::try_from(engine.cursor.accepted() - prior)?;
        model.stream = Some(SavedStream {
            cursor: engine.cursor,
            last_batch: if accepted == 0 {
                previous.context("no previous receipt")?
            } else {
                id
            },
        });
        Ok((windows, accepted))
    }
}

enum Input {
    Batch(Batch),
    Frames(Frames),
}

impl Batch {
    pub fn append(self, path: &Path, name: &str) -> Result<Value> {
        write(path, name, Input::Batch(self))
    }

    fn windows(self, model: &Model) -> Result<Vec<Window>> {
        ensure!(
            model.stream.is_none(),
            "this watch receives partition frames"
        );
        let windows = self.windows;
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
        Ok(windows)
    }
}

fn write(path: &Path, name: &str, input: Input) -> Result<Value> {
    validate_name(name)?;
    ensure!(path.is_file(), "initialize the watch first");
    let mut db = connect(path, true)?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let (origin, mut model) = load(&tx, name)?;
    let (mut windows, accepted, frame_count) = match input {
        Input::Batch(b) => (b.windows(&model)?, 0, 0),
        Input::Frames(f) => {
            let count = f.frames.len();
            let (w, accepted) = f.aggregate(&mut model)?;
            (w, accepted, count)
        }
    };
    let through = model.reference.through_tick;
    ensure!(
        windows.len() * model.policy.layout.width() <= 100_000,
        "watch exceeds 100000 histogram cells"
    );
    // Retry checks and scoring share the same locked cursor. A concurrent
    // writer cannot slip in between reading and advancing the checkpoint.
    let seen = windows.partition_point(|w| w.tick <= through);
    for window in &mut windows {
        window.layout.normalize_zeros();
    }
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
    }
    if !entries.is_empty() || accepted > 0 {
        tx.execute(
            "UPDATE watches SET model=?1 WHERE name=?2",
            params![model.encode(name, origin)?, name],
        )?;
    }
    tx.commit()?;
    let mut result = json!({"name":name,"shadow_only":true,"through_tick":model.reference.through_tick,
                  "inserted":entries.len(),"replayed":seen,"openings":openings,"entries":entries});
    if frame_count > 0 {
        result["accepted_frames"] = json!(accepted);
        result["replayed_frames"] = json!(frame_count - accepted);
    }
    model.progress(&mut result);
    Ok(result)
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
        model.progress(&mut result);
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
