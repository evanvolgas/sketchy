//! Follow-up to soak.rs. See research/hybrid.md. No dependence on clock or log files.
use anyhow::{Result, ensure};
use sketchy::{
    Counts, Monitor, Policy, Window,
    calibration::{Costs, Interval, evaluate},
};

const HOUR: u64 = 3600;
const PARTS: u64 = 12;
const COSTS: Costs = Costs {
    miss: 10.,
    false_open: 1.,
    late_tick: 0.2,
    false_active_tick: 0.1,
};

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
        "rules":[{"signal":"nulls","threshold":0.02,"action":"incident"},
                 {"signal":"shape","threshold":0.1,"action":"review"}]
    }"#,
    )
    .unwrap()
}

// Independent transcription of soak.rs's generator through the final-window
// boundary. Count the exact oracle totals instead of replaying frame transport.
// Even the shuffle and delivery draws must advance the RNG to keep parity.
fn next_window(rng: &mut Rng, t: u64, p: &Policy, confounded: bool) -> (Window, bool, u64) {
    let phase = t % 120;
    let short = (t / 120).is_multiple_of(3);
    let broken = (80..if short { 81 } else { 85 }).contains(&phase);
    let mut rate = [10, 20, 60, 25][t as usize % 4];
    if phase == 54 && rng.draw(10) < 8 {
        rate += if confounded { 70 } else { 50 };
    }
    if broken {
        rate += if (t / 120) % 4 == 1 {
            30
        } else if confounded {
            55
        } else {
            95
        };
    }
    let high = if (64..70).contains(&phase) { 600 } else { 100 };
    let mut counts = Counts::empty(&p.layout);
    for partition in 0..PARTS {
        for _ in 0..50 + rng.draw(50) {
            if rng.draw(1000) < rate {
                counts.nulls += 1;
            } else {
                counts.bins[usize::from(rng.draw(1000) < high + 10 * partition)] += 1;
            }
        }
    }
    for i in (2..=PARTS).rev() {
        rng.draw(i);
    }
    let mut copies = 0;
    let mut complete = true;
    for _ in 0..PARTS {
        complete &= rng.draw(1000) != 0;
        copies += u64::from(rng.draw(100) < 7);
    }
    if !complete {
        counts = Counts::empty(&p.layout);
    }
    (
        Window {
            series: p.series.clone(),
            layout: p.layout.clone(),
            tick: t,
            complete,
            counts,
        },
        broken,
        copies,
    )
}

#[derive(Default)]
struct Totals {
    hours: u64,
    misses: u64,
    short_misses: u64,
    short_weak_misses: u64,
    false_opens: u64,
    late: u64,
    outside: u64,
    reviews: u64,
    cost: f64,
}

impl Totals {
    fn add(&mut self, p: &Policy, windows: &[Window], labels: &[Interval]) -> Result<()> {
        let s = evaluate(p, windows, labels, COSTS)?;
        ensure!(s.labeled_training_ticks == 0 && labels.len() == 30);
        // Replay once more to attribute misses by duration and effect.
        let mut m = Monitor::new(p.clone())?;
        let mut opened = vec![];
        for w in windows {
            if m.observe(w.clone())?.transition.as_deref() == Some("opened") {
                opened.push(w.tick);
            }
        }
        let mut missed = 0;
        for label in labels {
            if opened
                .iter()
                .any(|t| (label.first..=label.last).contains(t))
            {
                continue;
            }
            missed += 1;
            if label.first == label.last {
                self.short_misses += 1;
                self.short_weak_misses += u64::from((label.first / 120) % 4 == 1);
            }
        }
        ensure!(missed == s.missed && opened.len() as u64 == s.matched + s.false_opens);
        self.hours += 1;
        self.misses += s.missed;
        self.false_opens += s.false_opens;
        self.late += s.delay_ticks;
        self.outside += s.false_active_ticks;
        self.reviews += s.candidate_ticks;
        self.cost += s.cost;
        Ok(())
    }
}

fn run(scenario: &str, seeds: &[u64], hours: std::ops::Range<u64>, confounded: bool) -> Result<()> {
    let p = policy();
    let arms = [
        ("once", 1, None),
        ("twice", 2, None),
        ("urgent6", 2, Some(0.06)),
        ("urgent8", 2, Some(0.08)),
    ];
    let mut totals = arms.map(|_| Totals::default());
    let mut weak_short = 0;
    let mut wins_vs_once = 0;
    let mut wins_vs_urgent8 = 0;
    for seed in seeds {
        let mut rng = Rng(*seed);
        let prior = totals.each_ref().map(|s| s.cost);
        for h in 0..hours.end {
            let mut windows = Vec::with_capacity(HOUR as usize);
            let mut labels = Vec::<Interval>::new();
            let mut copies = 0;
            for tick in h * HOUR..(h + 1) * HOUR {
                let (window, broken, retries) = next_window(&mut rng, tick, &p, confounded);
                windows.push(window);
                copies += retries;
                if broken {
                    if let Some(label) = labels.last_mut()
                        && label.last + 1 == tick
                    {
                        label.last = tick;
                    } else {
                        labels.push(Interval {
                            first: tick,
                            last: tick,
                            signal: None,
                        });
                    }
                }
            }
            if !hours.contains(&h) {
                continue;
            }
            if *seed == 311421 && h == 0 {
                let missing = windows.iter().filter(|w| !w.complete).count();
                ensure!(
                    (copies, missing) == (3034, 47),
                    "generator differs from the first soak hour"
                );
                println!("parity copies={copies} missing={missing}");
            }
            weak_short += labels
                .iter()
                .filter(|l| l.first == l.last && (l.first / 120) % 4 == 1)
                .count();
            for (total, (_, after, urgent)) in totals.iter_mut().zip(arms) {
                let mut arm = p.clone();
                arm.open_after = after;
                arm.rules[0].urgent_threshold = urgent;
                total.add(&arm, &windows, &labels)?;
            }
        }
        let costs =
            std::array::from_fn::<_, 4, _>(|i| ((totals[i].cost - prior[i]) * 10.).round() as u64);
        wins_vs_once += usize::from(costs[2] < costs[0]);
        wins_vs_urgent8 += usize::from(costs[2] < costs[3]);
    }
    let n = totals[0].hours;
    ensure!(totals.iter().all(|s| s.reviews == totals[0].reviews));
    println!(
        "{scenario}: hours={n} incidents={} short={} short_weak={weak_short}",
        30 * n,
        10 * n
    );
    for (s, (arm, _, _)) in totals.iter().zip(arms) {
        println!(
            "{arm} misses={} short={} short_weak={} false_opens={} delay={} outside={} reviews={} cost={:.1}",
            s.misses,
            s.short_misses,
            s.short_weak_misses,
            s.false_opens,
            s.late,
            s.outside,
            s.reviews,
            s.cost
        );
    }
    println!(
        "urgent6 lower cost over {} seeds: vs once={wins_vs_once}, vs urgent8={wins_vs_urgent8}",
        seeds.len()
    );
    Ok(())
}

fn main() -> Result<()> {
    let seeds: Vec<_> = (1..=16)
        .map(|i| 0x9e3779b97f4a7c15u64.wrapping_mul(i))
        .collect();
    run("first-hour reproduction", &[311421], 0..1, false)?;
    run("simulation hours 2 to 4", &[311421], 1..4, false)?;
    run("fresh seeds", &seeds, 0..4, false)?;
    run("confounded shifts", &seeds, 0..4, true)
}
