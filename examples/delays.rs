//! Audit the wall-clock delay experiment from research/delays.md.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize, Debug, PartialEq, Eq)]
struct Row {
    tick: usize,
    method: String,
    rows: u64,
    high: u64,
    nulls: u64,
    batches: u64,
}

impl Row {
    fn same(&self, other: &Self) -> bool {
        (self.rows, self.high, self.nulls, self.batches)
            == (other.rows, other.high, other.nulls, other.batches)
    }
    fn spike(&self) -> bool {
        self.rows > 0 && self.nulls * 10 >= self.rows
    }
    fn shift(&self) -> bool {
        let valid = self.rows - self.nulls;
        valid > 0 && (self.high as f64 / valid as f64 - 0.68 / 3.).abs() >= 0.1
    }
}
fn main() -> Result<()> {
    let path = std::env::args().nth(1).context("expected windows.csv")?;
    let mut data = BTreeMap::<String, BTreeMap<usize, Row>>::new();
    for row in csv::Reader::from_path(path)?.deserialize() {
        let r: Row = row?;
        ensure!(r.high + r.nulls <= r.rows);
        ensure!(
            data.entry(r.method.clone())
                .or_default()
                .insert(r.tick, r)
                .is_none()
        );
    }
    let truth = data
        .remove("truth")
        .context("experiment has not finished")?;
    let n = truth.len();
    ensure!(n > 0 && n.is_multiple_of(72) && data.len() == 6);
    println!(
        "ticks {n} cycles {} truth_rows {}",
        n / 72,
        truth.values().map(|r| r.rows).sum::<u64>()
    );
    println!(
        "method,changed,wrong_count,hidden_by_count,spurious_shape,missed_spike_ticks,extra_spike_ticks,certified_event_hits,delay_sum_ticks"
    );
    for (k, v) in &data {
        ensure!(v.len() == n);
        let (
            mut changed,
            mut count,
            mut hidden,
            mut shape,
            mut miss,
            mut extra,
            mut hits,
            mut delay,
        ) = (0, 0, 0, 0, 0, 0, 0, 0);
        for t in 0..n {
            let (r, original) = (&v[&t], &truth[&t]);
            ensure!(original.batches == 15);
            if !r.same(original) {
                changed += 1;
                if r.batches == 15 {
                    hidden += 1;
                }
            }
            if r.batches != 15 {
                count += 1;
            }
            if r.shift() && !original.shift() {
                shape += 1;
            }
            if !r.spike() && original.spike() {
                miss += 1;
            }
            if r.spike() && !original.spike() {
                extra += 1;
            }
        }
        // Only the deduplicated event-time methods have disjoint identities per
        // source window, making 15 received batches a sufficient check here.
        let timing = if k.starts_with("event") {
            for start in (47..n).step_by(72) {
                if let Some(t) = (start + 1..start + 4)
                    .find(|&t| (t - 1..=t).all(|i| v[&i].batches == 15 && v[&i].spike()))
                {
                    hits += 1;
                    delay += t - start;
                }
            }
            format!("{hits},{delay}")
        } else {
            "NA,NA".to_string()
        };
        println!("{k},{changed},{count},{hidden},{shape},{miss},{extra},{timing}");
    }
    Ok(())
}
