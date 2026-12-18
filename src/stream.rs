//! Bounded event-time aggregation of already-profiled partition batches.

use crate::{Counts, Layout, Policy, Window};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, Read, Write};

const MAX_PARTITIONS: usize = 256;
const MAX_PENDING: u64 = 128;
const REPLAY_HISTORY: usize = 8;
const MAX_LINE_BYTES: usize = 128 * 1024;

/// Logical envelope offsets are consecutive from zero per partition, including
/// control messages. They need not equal a broker's physical offsets.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub series: String,
    pub layout: Layout,
    pub partition: usize,
    pub offset: u64,
    pub tick: u64,
    pub payload: Payload,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Payload {
    /// A disjoint increment, never a running total.
    Batch(Counts),
    /// Inclusive event-time watermark for exactly the next tick in order.
    Watermark { rows: u64 },
    /// The partition finalizes this tick without certifying coverage.
    Missing,
}

#[derive(Default, Serialize, Deserialize)]
struct Partition {
    next_offset: u64,
    next_tick: u64,
    recent: VecDeque<String>,
}

impl Partition {
    fn is_replay(&self, offset: u64, fingerprint: &str) -> Result<bool> {
        ensure!(
            offset <= self.next_offset,
            "offset gap, expected {}",
            self.next_offset
        );
        let age = self.next_offset - offset;
        if age == 0 {
            return Ok(false);
        }
        ensure!(
            age <= self.recent.len() as u64,
            "replay outside retained history"
        );
        ensure!(
            self.recent[self.recent.len() - age as usize] == fingerprint,
            "conflicting replay"
        );
        Ok(true)
    }
}

#[derive(Serialize, Deserialize)]
struct Pending {
    counts: Counts,
    partition_rows: Vec<u64>,
    closed: usize,
    complete: bool,
}

/// Holds a single histogram per pending tick and a row total per partition.
/// An accepted frame can close at most one global window.
pub struct Aggregator {
    series: String,
    layout: Layout,
    pub(crate) cursor: Cursor,
}

// Only the trusted watch store can resume a cursor. Standalone streams
// continue to start from zero and keep all state in memory.
#[derive(Serialize, Deserialize)]
pub(crate) struct Cursor {
    partitions: Vec<Partition>,
    pending: BTreeMap<u64, Pending>,
    next_emit: u64,
}

#[cfg(feature = "history")]
impl Cursor {
    pub(crate) fn accepted(&self) -> u128 {
        self.partitions
            .iter()
            .map(|p| u128::from(p.next_offset))
            .sum()
    }

    pub(crate) fn progress(&self) -> serde_json::Value {
        serde_json::json!({"next_offsets":self.partitions.iter().map(|p|p.next_offset).collect::<Vec<_>>(),
            "next_tick":self.next_emit,"pending":self.pending.len()})
    }

    pub(crate) fn resume(
        self,
        policy: &Policy,
        partitions: usize,
        first: u64,
    ) -> Result<Aggregator> {
        ensure!(
            partitions == self.partitions.len() && first == self.next_emit,
            "partition count or stream checkpoint changed"
        );
        Ok(Aggregator {
            series: policy.series.clone(),
            layout: policy.layout.clone(),
            cursor: self,
        })
    }
}

impl Aggregator {
    pub fn new(policy: Policy, partitions: usize) -> Result<Self> {
        Self::start(policy, partitions, 0)
    }

    pub(crate) fn start(policy: Policy, partitions: usize, first: u64) -> Result<Self> {
        policy.validate()?;
        ensure!(
            (1..=MAX_PARTITIONS).contains(&partitions),
            "expected 1..={MAX_PARTITIONS} partitions"
        );
        Ok(Self {
            series: policy.series,
            layout: policy.layout,
            cursor: Cursor {
                partitions: (0..partitions)
                    .map(|_| Partition {
                        next_tick: first,
                        ..Partition::default()
                    })
                    .collect(),
                pending: BTreeMap::new(),
                next_emit: first,
            },
        })
    }

    /// Rejects invalid input without advancing the offset or changing counts.
    pub fn accept(&mut self, frame: Frame) -> Result<Option<Window>> {
        ensure!(
            frame.series == self.series && frame.layout == self.layout,
            "series or layout mismatch"
        );
        let n = self.cursor.partitions.len();
        let id = frame.partition;
        let p = self
            .cursor
            .partitions
            .get_mut(id)
            .context("unknown partition")?;
        // Bound replay history independently of histogram width. Series,
        // layout and partition were checked before selecting this cursor.
        let fingerprint = crate::wap::digest((frame.tick, &frame.payload))?;
        if p.is_replay(frame.offset, &fingerprint)? {
            return Ok(None);
        }
        let tick = frame.tick;
        ensure!(
            frame.offset != u64::MAX && tick != u64::MAX,
            "tick or offset exhausted"
        );
        ensure!(tick >= p.next_tick, "late frame after partition watermark");
        ensure!(
            tick - self.cursor.next_emit < MAX_PENDING,
            "partition skew exceeds {MAX_PENDING} tick buffer"
        );

        // Check all fallible conditions before modifying the state. A new tick
        // is inserted only after the first batch or marker has been validated.
        let existing = self.cursor.pending.get(&tick);
        let merged = match &frame.payload {
            Payload::Batch(delta) => {
                delta.validate(&self.layout)?;
                Some(match existing {
                    Some(w) => w.counts.merge(delta, &self.layout)?,
                    None => delta.clone(),
                })
            }
            marker => {
                ensure!(
                    tick == p.next_tick,
                    "skipped watermark, expected tick {}",
                    p.next_tick
                );
                if let Payload::Watermark { rows } = marker {
                    let observed = existing.map_or(0, |w| w.partition_rows[id]);
                    ensure!(
                        observed == *rows,
                        "watermark row mismatch, expected {rows}, observed {observed}"
                    );
                }
                None
            }
        };

        let w = self.cursor.pending.entry(tick).or_insert_with(|| Pending {
            counts: Counts::empty(&self.layout),
            partition_rows: vec![0; n],
            closed: 0,
            complete: true,
        });
        if let Some(counts) = merged {
            w.partition_rows[id] += counts.rows() - w.counts.rows();
            w.counts = counts;
        } else {
            p.next_tick += 1;
            w.closed += 1;
            w.complete &= frame.payload != Payload::Missing;
        }
        p.next_offset += 1;
        if p.recent.len() == REPLAY_HISTORY {
            p.recent.pop_front();
        }
        p.recent.push_back(fingerprint);
        if w.closed < n {
            return Ok(None);
        }

        // Each partition closes exactly one tick in order, so the last
        // partition can finish only the earliest outstanding global tick.
        debug_assert_eq!(tick, self.cursor.next_emit);
        self.cursor.next_emit += 1;
        let w = self
            .cursor
            .pending
            .remove(&tick)
            .expect("just updated tick");
        Ok(Some(Window {
            tick,
            series: self.series.clone(),
            layout: self.layout.clone(),
            complete: w.complete,
            counts: if w.complete {
                w.counts
            } else {
                Counts::empty(&self.layout)
            },
        }))
    }

    /// EOF carries no event-time assertion. Unfinished coverage is an error.
    pub fn finish(self) -> Result<()> {
        ensure!(
            self.cursor.pending.is_empty(),
            "unfinished stream, waiting for tick {}",
            self.cursor.next_emit
        );
        ensure!(
            self.cursor.next_emit > 0,
            "stream contained no finalized ticks"
        );
        Ok(())
    }
}

/// Transform a stream of newline-delimited frames to newline-delimited windows.
/// Successful prefixes may already be written when a later input or I/O error occurs.
pub fn run(
    policy: Policy,
    partitions: usize,
    input: impl BufRead,
    output: impl Write,
) -> Result<()> {
    run_checked(policy, partitions, None, input, output)
}

/// When a manifest gives a final count, reject even a clean-looking prefix.
/// Stage the output until success when consuming a finite replay.
pub fn run_checked(
    policy: Policy,
    partitions: usize,
    expected_ticks: Option<u64>,
    mut input: impl BufRead,
    mut output: impl Write,
) -> Result<()> {
    let mut engine = Aggregator::new(policy, partitions)?;
    let mut line = Vec::new();
    for index in 1_u64.. {
        line.clear();
        let size = (&mut input)
            .take(MAX_LINE_BYTES as u64 + 1)
            .read_until(b'\n', &mut line)?;
        if size == 0 {
            break;
        }
        ensure!(
            size <= MAX_LINE_BYTES,
            "frame {index} exceeds {MAX_LINE_BYTES} bytes"
        );
        let frame: Frame =
            serde_json::from_slice(&line).with_context(|| format!("invalid frame {index}"))?;
        let partition = frame.partition;
        let tick = frame.tick;
        ensure!(
            expected_ticks.is_none_or(|n| tick < n),
            "frame beyond expected horizon"
        );
        let offset = frame.offset;
        if let Some(w) = engine.accept(frame).with_context(|| {
            format!("frame {index}, partition {partition}, offset {offset}, tick {tick}")
        })? {
            serde_json::to_writer(&mut output, &w)?;
            output.write_all(b"\n")?;
            output.flush()?;
        }
    }
    ensure!(
        expected_ticks.is_none_or(|n| n == engine.cursor.next_emit),
        "stream ended before expected horizon"
    );
    engine.finish()
}
