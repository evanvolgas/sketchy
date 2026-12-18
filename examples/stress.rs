//! Seeded calibration, holdout and a paired no-fault control. See research/stress.md.
use anyhow::{Result, ensure};
use sketchy::{
    Action, Counts, Layout, Monitor, Policy, Rule, Signal, Window,
    calibration::{Calibration, Costs, Interval, Score, evaluate},
    compare,
};

const WARM: u64 = 8 * 24;
const MONTH: u64 = 30 * 24;
const FIT: u64 = 8;
const TEST: u64 = 32;
const CASES: usize = 8;
const BLOCK: u64 = MONTH / CASES as u64;
const COSTS: Costs = Costs {
    miss: 10.,
    false_open: 1.,
    late_tick: 0.1,
    false_active_tick: 0.1,
};

// SplitMix64, deterministic for reproducibility. Probabilities in basis points.
struct Rng(u64);
impl Rng {
    fn draw(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z as u128 * 10_000) >> 64) as u64
    }
}

fn grid() -> Vec<Policy> {
    let mut out = vec![];
    for mode in 0..3 {
        for nulls in [0.025, 0.05, 0.09] {
            for shape in [0.08, 0.12, 0.20] {
                let rule = |signal, threshold, urgent| Rule {
                    signal,
                    threshold,
                    urgent_threshold: (mode == 2).then_some(urgent),
                    action: Action::Incident,
                };
                out.push(Policy {
                    series: "line_items.v1".into(),
                    layout: Layout {
                        column: "price".into(),
                        cuts: vec![10.],
                        levels: vec![],
                    },
                    train: 8,
                    period: 24,
                    min_rows: 100,
                    open_after: if mode == 0 { 1 } else { 2 },
                    close_after: 2,
                    rules: vec![
                        rule(Signal::Nulls, nulls, 0.11),
                        rule(Signal::Shape, shape, 0.24),
                    ],
                });
            }
        }
    }
    out
}

// Each 90-hour block has one benign excursion, then one injected fault.
// Case bits determine fault type (shape 4), severity (large 2), duration (long 1).
struct Trial {
    observed: Vec<Window>,
    control: Vec<Window>,
    labels: Vec<Interval>,
    order: [usize; CASES],
}

fn generate(seed: u64, rows: u64, persistence: u64, spec: &Policy) -> Trial {
    let mut schedule = Rng(seed * 3 + 1);
    let mut regimes = Rng(seed * 3 + 2);
    let mut draws = Rng(seed * 3 + 3);
    let mut order = std::array::from_fn(|i| i);
    for i in (1..CASES).rev() {
        order.swap(i, schedule.draw() as usize % (i + 1));
    }
    let mut observed = vec![];
    let mut control = vec![];
    let mut labels = vec![];
    let mut busy = regimes.draw() < 5000;
    for (block, &case) in order.iter().enumerate() {
        let start = WARM + block as u64 * BLOCK;
        let benign = start + 10 + schedule.draw() % 15;
        let benign_len = 1 + schedule.draw() % 3;
        let redaction = schedule.draw() < 5000;
        let first = start + 50 + schedule.draw() % 24;
        let last = first + if case & 1 == 0 { 0 } else { 4 };
        labels.push(Interval {
            signal: None,
            first,
            last,
        });
        for tick in (if block == 0 { 0 } else { start })..start + BLOCK {
            let refresh = regimes.draw() >= persistence;
            let new_state = regimes.draw() < 5000;
            if refresh {
                busy = new_state;
            }
            let day = (8..18).contains(&(tick % 24));
            let special = (benign..benign + benign_len).contains(&tick);
            let null_rate = 200
                + 200 * u64::from(busy)
                + 300 * u64::from(day)
                + 450 * u64::from(special && redaction);
            let high_rate = 1_500
                + 900 * u64::from(busy)
                + 1_500 * u64::from(day)
                + 1_000 * u64::from(special && !redaction);
            let corruption = if (first..=last).contains(&tick) {
                [400, 1_500, 1_200, 3_600][case / 2]
            } else {
                0
            };
            // Make exactly the same random draws in clean and corrupted populations.
            // A price unit error moves affected non-null rows into the high bin.
            let mut clean = [0; 3];
            let mut bad = [0; 3];
            for _ in 0..rows {
                let is_null = draws.draw() < null_rate;
                let price = usize::from(draws.draw() < high_rate);
                let faulty = draws.draw() < corruption;
                let original = if is_null { 2 } else { price };
                clean[original] += 1;
                bad[if faulty && !is_null {
                    if case < 4 { 2 } else { 1 }
                } else {
                    original
                }] += 1;
            }
            let window = |[low, high, nulls]: [u64; 3]| Window {
                series: spec.series.clone(),
                layout: spec.layout.clone(),
                tick,
                complete: true,
                counts: Counts {
                    bins: vec![low, high],
                    nulls,
                    invalid: 0,
                },
            };
            observed.push(window(bad));
            control.push(window(clean));
        }
    }
    Trial {
        observed,
        control,
        labels,
        order,
    }
}

#[derive(Default)]
struct Totals {
    misses: u64,
    false_opens: u64,
    active: u64,
    delay: u64,
    candidates: u64,
}
impl Totals {
    fn add(&mut self, s: &Score) {
        self.misses += s.missed;
        self.false_opens += s.false_opens;
        self.active += s.false_active_ticks;
        self.delay += s.delay_ticks;
        self.candidates += s.candidate_ticks;
    }
    fn loss(&self, ratio: u64) -> u64 {
        10 * (ratio * self.misses + self.false_opens) + self.active + self.delay
    }
    fn feasible(&self, months: u64) -> bool {
        self.misses <= months && self.false_opens <= months
    }
}

fn fit(grid: &[Policy], rows: u64, persistence: u64) -> Result<Vec<Totals>> {
    let mut totals: Vec<_> = grid.iter().map(|_| Totals::default()).collect();
    for seed in 0..FIT {
        let t = generate(seed, rows, persistence, &grid[0]);
        // Use all candidate scores. Apply budgets to pooled counts across independent replays.
        let result = Calibration {
            candidates: grid.to_vec(),
            windows: t.observed,
            labels: t.labels,
            costs: COSTS,
            max_false_opens: 1,
            max_misses: 1,
        }
        .run()?;
        for (total, s) in totals.iter_mut().zip(result.scores) {
            total.add(&s);
        }
    }
    Ok(totals)
}

fn audit(p: &Policy, t: &Trial) -> Result<([u64; CASES], u64)> {
    let mut clean = Monitor::new(p.clone())?;
    let mut observed = Monitor::new(p.clone())?;
    let mut clean_opens = 0;
    let mut hits = [0; CASES];
    let mut active = false;
    let mut correct = false;
    for (before, after) in t.control.iter().zip(&t.observed) {
        let c = clean.observe(before.clone())?;
        let d = observed.observe(after.clone())?;
        clean_opens += u64::from(c.transition.as_deref() == Some("opened"));
        if d.tick < WARM {
            continue;
        }
        let block = ((d.tick - WARM) / BLOCK) as usize;
        let label = t.labels[block];
        if (label.first..=label.last).contains(&d.tick) {
            let case = t.order[block];
            active |= c.incident;
            correct |= d.transition.as_deref() == Some("opened") && d.signals[case / 4].active;
            if d.tick == label.last {
                hits[case] = u64::from(correct && !active);
                active = false;
                correct = false;
            }
        }
    }
    Ok((hits, clean_opens))
}

fn experiment(grid: &[Policy], rows: u64, persistence: u64) -> Result<()> {
    let train = fit(grid, rows, persistence)?;
    let choose = |range: std::ops::Range<usize>, ratio: u64, strict: bool| {
        range
            .filter(|&i| !strict || train[i].feasible(FIT))
            .min_by_key(|&i| (train[i].loss(ratio), train[i].misses, train[i].false_opens))
    };
    // Lock all selections before generating any holdout histories.
    let selections = [
        ("2x", choose(0..27, 2, false)),
        ("10x", choose(0..27, 10, false)),
        ("50x", choose(0..27, 50, false)),
        ("strict10", choose(0..27, 10, true)),
        ("one10", choose(0..9, 10, false)),
        ("two10", choose(9..18, 10, false)),
        ("urgent10", choose(18..27, 10, false)),
    ];
    let held: Vec<_> = (FIT..FIT + TEST)
        .map(|s| generate(s, rows, persistence, &grid[0]))
        .collect();
    for (label, index) in selections {
        let Some(i) = index else {
            println!("{rows} {persistence} {label} infeasible");
            continue;
        };
        let p = &grid[i];
        let mut totals = Totals::default();
        let mut hits = [0; CASES];
        let mut opens = vec![];
        let mut clean_opens = 0;
        for t in &held {
            let s = evaluate(p, &t.observed, &t.labels, COSTS)?;
            ensure!(s.unavailable_ticks == WARM);
            totals.add(&s);
            opens.push(s.false_opens);
            let (incremental, clean) = audit(p, t)?;
            for (h, x) in hits.iter_mut().zip(incremental) {
                *h += x;
            }
            clean_opens += clean;
        }
        opens.sort_unstable();
        let q90 = opens[(opens.len() * 9).div_ceil(10) - 1];
        let x = &train[i];
        println!(
            "{rows} {persistence} {label} {i} {} {} {} {} {q90} {} {} {} {clean_opens} {hits:?}",
            x.misses,
            x.false_opens,
            totals.misses,
            totals.false_opens,
            totals.active,
            totals.delay,
            totals.candidates
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let grid = grid();
    let layout = &grid[0].layout;
    let base = layout.profile(format!("price\n{}", "11\n".repeat(300)).as_bytes())?;
    let current = layout.profile(format!("price\n{}", "19\n".repeat(300)).as_bytes())?;
    ensure!(base == current && compare(layout, &base, 1, &current)?.shape == Some(0.));
    println!(
        "rows persistence selection index fitMiss fitFP miss FP p90FP falseActive delay review cleanFP incrementalByCase"
    );
    for rows in [300, 3000] {
        for persistence in [0, 9200] {
            experiment(&grid, rows, persistence)?;
        }
    }
    Ok(())
}
