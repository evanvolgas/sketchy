//! Counterfactual drift evaluation on UCI Online Retail. See research/retail.md.
use anyhow::{Context, Result, ensure};
use calamine::{DataType, Reader, Xlsx, open_workbook};
use sketchy::{Action, Counts, Decision, Layout, Monitor, Policy, Rule, Signal, Window};
use std::ops::Range;

// Excel's whole-day serial 40513 is 2010-12-01 in this workbook.
const ORIGIN: usize = 40513;
const CAL: Range<usize> = 121..243; // Apr 1 to Jul 31
const TEST: Range<usize> = 243..373; // Aug 1 to Dec 8
const MUTATIONS: [&str; 4] = ["x100_at_2pct", "x100_at_10pct", "null_at_10pct", "promo20"];
const SCENARIOS: usize = MUTATIONS.len() * 2;

struct Day {
    raw: Window,
    altered: [Window; MUTATIONS.len()],
    affected: [u64; MUTATIONS.len()],
}

fn load(path: &str, layout: &Layout) -> Result<Vec<Day>> {
    let mut workbook: Xlsx<_> = open_workbook(path)?;
    let sheet = workbook.worksheet_range("Online Retail")?;
    let mut rows = sheet.rows();
    let header = rows.next().context("missing header")?;
    ensure!(
        sheet.get_size() == (541910, 8)
            && header[0].get_string() == Some("InvoiceNo")
            && header[4].get_string() == Some("InvoiceDate")
            && header[5].get_string() == Some("UnitPrice"),
        "unexpected workbook"
    );
    let mut days: Vec<_> = (0..=TEST.end)
        .map(|tick| {
            let raw = Window {
                series: "lines.price.v1".into(),
                layout: layout.clone(),
                tick: tick as u64,
                complete: false,
                counts: Counts::empty(layout),
            };
            Day {
                altered: std::array::from_fn(|_| raw.clone()),
                raw,
                affected: [0; 4],
            }
        })
        .collect();
    let bin = |price| layout.cuts.partition_point(|&cut| cut <= price);
    for row in rows {
        let serial = row[4].get_datetime().context("date")?.as_f64() as usize;
        let day = days
            .get_mut(serial.checked_sub(ORIGIN).context("early date")?)
            .context("late date")?;
        let price = row[5].as_f64().filter(|p| p.is_finite()).context("price")?;
        // Assign whole invoices, never independent invoice lines. A fixed FNV-1a
        // hash keeps each invoice in the same treatment cohort across experiments.
        let bucket = row[0]
            .to_string()
            .bytes()
            .fold(0xcbf29ce484222325u64, |h, byte| {
                (h ^ byte as u64).wrapping_mul(0x100000001b3)
            })
            % 100;
        day.raw.counts.bins[bin(price)] += 1;
        day.raw.complete = true;
        let variants = [
            Some(if bucket < 2 { price * 100. } else { price }),
            Some(if bucket < 10 { price * 100. } else { price }),
            (bucket >= 10).then_some(price),
            Some(if price > 0. { price * 0.8 } else { price }),
        ];
        for (i, value) in variants.into_iter().enumerate() {
            let w = &mut day.altered[i];
            w.complete = true;
            day.affected[i] += u64::from(value != Some(price));
            match value {
                Some(x) => w.counts.bins[bin(x)] += 1,
                None => w.counts.nulls += 1,
            }
        }
    }
    // Boundary dates may be partial. Absent days convey no completeness guarantee.
    for i in [0, TEST.end] {
        days[i].raw.complete = false;
        days[i].raw.counts = Counts::empty(layout);
    }
    Ok(days)
}

fn candidates(layout: &Layout) -> Vec<(String, Policy)> {
    let mut out = vec![];
    for (signal, thresholds) in [
        (Signal::Shape, [0.06, 0.10, 0.14, 0.18]),
        (Signal::Tail, [0.005, 0.010, 0.020, 0.040]),
    ] {
        for threshold in thresholds {
            for (mode, open_after, urgent) in
                [("once", 1, false), ("twice", 2, false), ("hybrid", 2, true)]
            {
                let incident = |signal, threshold| Rule {
                    signal,
                    threshold,
                    action: Action::Incident,
                    urgent_threshold: urgent.then_some(2. * threshold),
                };
                let rules = vec![incident(signal, threshold), incident(Signal::Nulls, 0.01)];
                out.push((
                    format!("{signal:?}_{threshold:.3}_{mode}"),
                    Policy {
                        series: "lines.price.v1".into(),
                        layout: layout.clone(),
                        train: 8,
                        period: 7,
                        min_rows: 200,
                        open_after,
                        close_after: 2,
                        rules,
                    },
                ));
            }
        }
    }
    out
}

#[derive(Default)]
struct Trials {
    tested: usize,
    hits: usize,
    delay: usize,
    coincident: usize,
}
impl Trials {
    fn rate(&self) -> f64 {
        self.hits as f64 / self.tested as f64
    }
}

struct ResultRow {
    active: usize,
    opens: usize,
    unsupported: usize,
    trials: [Trials; SCENARIOS],
    cost: f64,
}

fn opened(d: &Decision) -> bool {
    d.transition.as_deref() == Some("opened")
}

fn score(days: &[Day], split: Range<usize>, policy: &Policy) -> Result<ResultRow> {
    let mut monitor = Monitor::new(policy.clone())?;
    let raw = days[..split.end]
        .iter()
        .map(|d| monitor.observe(d.raw.clone()))
        .collect::<Result<Vec<_>>>()?;
    let baseline = &raw[split.clone()];
    ensure!(
        !baseline.iter().any(|d| d.status == "training"),
        "training leaks past cutoff"
    );
    let active = baseline.iter().filter(|d| d.incident).count();
    let opens = baseline.iter().filter(|d| opened(d)).count();
    let unsupported = baseline
        .iter()
        .filter(|d| d.evidence.is_none() || d.signals.iter().any(|s| s.value.is_none()))
        .count();
    let mut trials: [Trials; SCENARIOS] = std::array::from_fn(|_| Trials::default());
    for (index, trial) in trials.iter_mut().enumerate() {
        let variant = index / 2;
        let length = [1, 3][index % 2];
        for start in split.start..=split.end - length {
            if days[start].affected[variant] == 0 {
                continue;
            }
            trial.tested += 1;
            // Remove simultaneous unmodified openings from detection credit,
            // keeping them in the denominator as uncredited starts.
            if raw[start..start + length].iter().any(opened) {
                trial.coincident += 1;
                continue;
            }
            let mut injected = Monitor::new(policy.clone())?;
            for day in &days[..start] {
                injected.observe(day.raw.clone())?;
            }
            for (delay, day) in days[start..start + length].iter().enumerate() {
                if opened(&injected.observe(day.altered[variant].clone())?) {
                    trial.hits += 1;
                    trial.delay += delay;
                    break;
                }
            }
        }
        ensure!(trial.tested > 0, "no affected starts");
    }
    // Per 100 scheduled days. One failure and three authorized promotions.
    let miss_and_delay = trials[..6]
        .iter()
        .map(|t| 10. * (1. - t.rate()) + 0.2 * t.delay as f64 / t.tested as f64)
        .sum::<f64>()
        / 6.;
    let promo = (trials[6].rate() + trials[7].rate()) / 2.;
    let cost = 100. * (opens as f64 + 0.1 * active as f64) / split.len() as f64
        + miss_and_delay
        + 3. * promo;
    Ok(ResultRow {
        active,
        opens,
        unsupported,
        trials,
        cost,
    })
}

fn print_row(name: &str, row: &ResultRow) {
    print!(
        "{name:24} open={:3} active={:3} unavailable={:3} cost={:6.3}",
        row.opens, row.active, row.unsupported, row.cost
    );
    for trial in &row.trials {
        print!(" {}/{}", trial.hits, trial.tested);
    }
    println!();
}

fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .context("expected workbook path and optional --holdout")?;
    let layout = Layout {
        column: "UnitPrice".into(),
        cuts: vec![0., 1., 2., 5., 10., 25., 100.],
        levels: vec![],
    };
    let days = load(&path, &layout)?;
    let policies = candidates(&layout);
    println!("Calibration, in pairs of 1 day then 3 days for {MUTATIONS:?}");
    let calibration = policies
        .iter()
        .map(|(name, p)| {
            let result = score(&days, CAL, p)?;
            print_row(name, &result);
            Ok(result)
        })
        .collect::<Result<Vec<_>>>()?;
    let (best, _) = calibration
        .iter()
        .enumerate()
        .filter(|(_, r)| 100 * r.opens <= 2 * CAL.len())
        .min_by(|(_, a), (_, b)| a.cost.total_cmp(&b.cost))
        .context("no candidate under 2 background openings / 100 days")?;
    println!("Selected {}", policies[best].0);
    if std::env::args().nth(2).as_deref() == Some("--holdout") {
        println!("Holdout");
        let mut indices = vec![3, 4, 5, best / 3 * 3, best / 3 * 3 + 1, best / 3 * 3 + 2];
        indices.sort_unstable();
        indices.dedup();
        for i in indices {
            let (name, p) = &policies[i];
            let result = score(&days, TEST, p)?;
            print_row(name, &result);
            if i == best {
                for (j, t) in result.trials.iter().enumerate() {
                    println!(
                        "{} {}d hits={} uncredited={} coincident={} total_delay={}",
                        MUTATIONS[j / 2],
                        [1, 3][j % 2],
                        t.hits,
                        t.tested - t.hits,
                        t.coincident,
                        t.delay
                    );
                }
            }
        }
        for range in [1..CAL.start, CAL, TEST] {
            let part = &days[range.clone()];
            println!(
                "{range:?} observed_days={} rows={}",
                part.iter().filter(|d| d.raw.complete).count(),
                part.iter().flat_map(|d| &d.raw.counts.bins).sum::<u64>()
            );
        }
        for (i, name) in MUTATIONS.iter().enumerate() {
            let mut fractions: Vec<_> = days[TEST]
                .iter()
                .filter(|d| d.affected[i] > 0)
                .map(|d| 100. * d.affected[i] as f64 / d.raw.counts.bins.iter().sum::<u64>() as f64)
                .collect();
            fractions.sort_by(f64::total_cmp);
            let percentile = |p: usize| fractions[(fractions.len() - 1) * p / 100];
            println!(
                "{name} affected line share p10/p50/p90 = {:.2}% {:.2}% {:.2}%",
                percentile(10),
                percentile(50),
                percentile(90)
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn credits_new_openings_and_preserves_masked_starts() -> Result<()> {
        let layout = Layout {
            column: "UnitPrice".into(),
            cuts: vec![100.],
            levels: vec![],
        };
        let mut policy = candidates(&layout)[0].1.clone();
        policy.train = 1;
        policy.period = 1;
        let make = |tick: u64, tail: u64| Window {
            tick,
            complete: true,
            series: policy.series.clone(),
            layout: layout.clone(),
            counts: Counts {
                bins: vec![1000 - tail, tail],
                nulls: 0,
                invalid: 0,
            },
        };
        let mut days: Vec<_> = (0..6)
            .map(|tick| Day {
                raw: make(tick, 0),
                altered: std::array::from_fn(|_| make(tick, 100)),
                affected: [100; 4],
            })
            .collect();
        let once = score(&days, 1..6, &policy)?;
        assert_eq!((once.trials[0].hits, once.trials[1].hits), (5, 3));
        policy.open_after = 2;
        let twice = score(&days, 1..6, &policy)?;
        assert_eq!(
            (
                twice.trials[0].hits,
                twice.trials[1].hits,
                twice.trials[1].delay
            ),
            (0, 3, 3)
        );
        policy.open_after = 1;
        days[3].raw = make(3, 100);
        let masked = score(&days, 1..6, &policy)?;
        assert_eq!(
            (
                masked.trials[1].tested,
                masked.trials[1].coincident,
                masked.trials[1].hits
            ),
            (3, 3, 0)
        );
        Ok(())
    }
}
