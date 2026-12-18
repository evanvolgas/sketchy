//! A clock-paced event-time experiment. Use --live for 4 h or omit to replay immediately.
use anyhow::{Result, ensure};
use sketchy::{
    Counts, Policy, Window,
    calibration::{Costs, Interval, evaluate},
    stream::{Aggregator, Frame, Payload},
};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

const PARTS: usize = 12;
const HOUR: u64 = 3600;

struct Rng(u64);
impl Rng {
    fn draw(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 as u128 * n as u128) >> 64) as u64
    }
}

fn policy() -> Policy {
    serde_json::from_str(
        r#"{
        "series":"payments.v1","layout":{"column":"fee","cuts":[5]},
        "train":12,"period":4,"min_rows":250,"open_after":2,"close_after":2,
        "rules":[{"signal":"nulls","threshold":0.04,"action":"incident"},
                 {"signal":"shape","threshold":0.1,"action":"review"}]
    }"#,
    )
    .unwrap()
}

// A new issue once per 120 ticks, split between single-window and sustained
// corruption. Smaller shifts overlap benign fluctuations. Promotions are harmless.
fn simulate(t: u64, rng: &mut Rng) -> (Vec<Counts>, bool) {
    let phase = t % 120;
    let short = (t / 120).is_multiple_of(3);
    let broken = (80..if short { 81 } else { 85 }).contains(&phase);
    let mut rate = [10, 20, 60, 25][t as usize % 4];
    if phase == 54 && rng.draw(10) < 8 {
        rate += 50;
    }
    if broken {
        rate += if (t / 120) % 4 == 1 { 30 } else { 95 };
    }
    let profiles = (0..PARTS)
        .map(|p| {
            let mut c = Counts {
                bins: vec![0, 0],
                nulls: 0,
                invalid: 0,
            };
            let high = if (64..70).contains(&phase) { 600 } else { 100 };
            for _ in 0..50 + rng.draw(50) {
                if rng.draw(1000) < rate {
                    c.nulls += 1;
                } else {
                    c.bins[usize::from(rng.draw(1000) < high + 10 * p as u64)] += 1;
                }
            }
            c
        })
        .collect();
    (profiles, broken)
}
fn main() -> Result<()> {
    let live = std::env::args().any(|v| v == "--live");
    let start = Instant::now();
    let policy = policy();
    let mut aggregator = Aggregator::new(policy.clone(), PARTS)?;
    let mut rng = Rng(311421);
    let mut windows: Vec<Window> = vec![];
    let mut labels: Vec<Interval> = vec![];
    let mut copies = 0;
    let mut missing = 0;
    let mut lag_max = Duration::ZERO;
    println!("start {:?} live={live}", SystemTime::now());
    for t in 0..4 * HOUR {
        if live {
            let deadline = start + Duration::from_secs(t + 1);
            thread::sleep(deadline.saturating_duration_since(Instant::now()));
            lag_max = lag_max.max(deadline.elapsed());
        }
        let (profiles, broken) = simulate(t, &mut rng);
        if broken {
            if let Some(label) = labels.last_mut()
                && label.last + 1 == t
            {
                label.last = t;
            } else {
                labels.push(Interval {
                    signal: None,
                    first: t,
                    last: t,
                });
            }
        }
        let mut complete = true;
        let mut total = Counts::empty(&policy.layout);
        let mut order: Vec<_> = (0..PARTS).collect();
        for i in (1..PARTS).rev() {
            order.swap(i, rng.draw(i as u64 + 1) as usize);
        }
        for partition in order {
            let counts = &profiles[partition];
            total = total.merge(counts, &policy.layout)?;
            let absent = rng.draw(1000) == 0;
            complete &= !absent;
            let batch = Frame {
                series: policy.series.clone(),
                layout: policy.layout.clone(),
                partition,
                tick: t,
                offset: 2 * t,
                payload: Payload::Batch(if absent {
                    Counts::empty(&policy.layout)
                } else {
                    counts.clone()
                }),
            };
            ensure!(aggregator.accept(batch.clone())?.is_none());
            if rng.draw(100) < 7 {
                ensure!(aggregator.accept(batch.clone())?.is_none());
                copies += 1;
            }
            let marker = Frame {
                payload: if absent {
                    Payload::Missing
                } else {
                    Payload::Watermark {
                        rows: counts.nulls + counts.bins.iter().sum::<u64>(),
                    }
                },
                offset: 2 * t + 1,
                ..batch
            };
            if let Some(w) = aggregator.accept(marker)? {
                ensure!(w.tick == t && w.complete == complete);
                if complete {
                    ensure!(w.counts == total);
                } else {
                    missing += 1;
                    ensure!(w.counts == Counts::empty(&policy.layout));
                }
                windows.push(w);
            }
        }
        ensure!(windows.len() == t as usize + 1);
        if (t + 1) % HOUR == 0 {
            println!(
                "hour={} copies={copies} missing={missing} max_wake_delay_ms={} elapsed_s={:.3}",
                (t + 1) / HOUR,
                lag_max.as_millis(),
                start.elapsed().as_secs_f64()
            );
            let offset = (t + 1 - HOUR) as usize;
            let hourly: Vec<_> = labels
                .iter()
                .filter(|l| l.first >= offset as u64)
                .copied()
                .collect();
            for persistence in [1, 2, 3] {
                for threshold in [0.02, 0.04, 0.06, 0.08] {
                    let mut p = policy.clone();
                    p.open_after = persistence;
                    p.rules[0].threshold = threshold;
                    let score = evaluate(
                        &p,
                        &windows[offset..],
                        &hourly,
                        Costs {
                            miss: 10.,
                            false_open: 1.,
                            late_tick: 0.2,
                            false_active_tick: 0.1,
                        },
                    )?;
                    println!(
                        "persistence={persistence} threshold={threshold} {}",
                        serde_json::to_string(&score)?
                    );
                }
            }
        }
    }
    aggregator.finish()?;
    println!(
        "end {:?} elapsed_s={:.3}",
        SystemTime::now(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
