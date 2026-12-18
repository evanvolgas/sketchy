//! Matched WAP decisions on synthetic independent releases. See research/holds.md.
use anyhow::{Result, ensure};
use sketchy::{
    Action, Counts, Layout, Policy, Rule, Signal, Window,
    wap::{Audit, Contract, EvidenceSet, Field, Mode, Revision},
};
use std::collections::BTreeMap;

const SERIES: &str = "order_lines.price_cents.v1";
const N: usize = 1000;

#[derive(Clone, Copy, Debug)]
enum Fault {
    Ordinary,
    Promotion,
    Premium,
    Small,
    Broad,
    Swap,
}

impl Fault {
    fn from_slot(slot: u64) -> Self {
        match slot {
            0..90 => Self::Ordinary,
            90..95 => Self::Promotion,
            95..97 => Self::Small,
            97..99 => Self::Broad,
            _ => Self::Swap,
        }
    }
    fn harmful(self) -> bool {
        !matches!(self, Self::Ordinary | Self::Promotion | Self::Premium)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Gate {
    Publish,
    Shape,
    Exact,
    Noisy,
    NoisyStrict,
    NoisyTail,
}

const GATES: [Gate; 6] = [
    Gate::Publish,
    Gate::Shape,
    Gate::Exact,
    Gate::Noisy,
    Gate::NoisyStrict,
    Gate::NoisyTail,
];

struct Random(u64);
impl Random {
    fn price(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        [100, 200, 300, 400, 600, 700, 1000, 1200][(self.0 >> 61) as usize]
    }
}

fn profile(tick: u64, cents: impl Iterator<Item = u32>) -> Window {
    let layout = Layout {
        column: "price_cents".into(),
        cuts: vec![500., 10000.],
        levels: vec![],
    };
    let mut counts = Counts::empty(&layout);
    for price in cents {
        counts.bins[layout.cuts.partition_point(|&c| c <= f64::from(price))] += 1;
    }
    Window {
        tick,
        series: SERIES.into(),
        complete: true,
        layout,
        counts,
    }
}

// Fixed strata intentionally include faults that preserve the exact histogram.
// Each ledger is an array indexed by line ID. Neither is sent to Sketchy.
fn generate(seed: u64, fault: Fault) -> (EvidenceSet, u64, u64) {
    let mut rng = Random(seed.wrapping_mul(0x9e3779b97f4a7c15));
    let history = (0..8)
        .map(|i| profile(i, (0..N).map(|_| rng.price())))
        .collect();
    let prices: Vec<_> = (0..N).map(|_| rng.price()).collect();
    let mut truth: Vec<_> = prices
        .iter()
        .map(|p| {
            if matches!(fault, Fault::Promotion) {
                p * 4 / 5
            } else {
                *p
            }
        })
        .collect();
    if matches!(fault, Fault::Premium) {
        // Same price vector as the broad fault, this time approved upstream.
        truth[..200].iter_mut().for_each(|p| *p *= 100);
    }
    let mut staged = truth.clone();
    match fault {
        Fault::Small => staged[..20].iter_mut().for_each(|p| *p *= 100),
        Fault::Broad => staged[..200].iter_mut().for_each(|p| *p *= 100),
        Fault::Swap => {
            let j = staged.iter().position(|&v| v != staged[0]).unwrap();
            staged.swap(0, j);
        }
        _ => (),
    }
    let imperfect = match fault {
        _ if fault.harmful() && seed % 100 < 20 => &staged, // common upstream defect
        Fault::Promotion | Fault::Premium if seed % 100 < 4 => &prices,
        _ => &truth,
    };
    let mismatches =
        |ledger: &[u32]| staged.iter().zip(ledger).filter(|(a, b)| a != b).count() as u64;
    let data = EvidenceSet {
        history,
        published: None,
        candidate: profile(8, staged.iter().copied()),
    };
    (data, mismatches(&truth), mismatches(imperfect))
}

fn field(gate: Gate, layout: &Layout) -> Field {
    let mut rules = vec![Rule {
        signal: Signal::Shape,
        threshold: 0.08,
        action: Action::Review,
        urgent_threshold: None,
    }];
    if gate == Gate::NoisyTail {
        rules.push(Rule {
            signal: Signal::Tail,
            threshold: 0.08,
            action: Action::Incident,
            urgent_threshold: None,
        });
    }
    Field {
        policy: Policy {
            series: SERIES.into(),
            layout: layout.clone(),
            train: 8,
            period: 1,
            min_rows: 200,
            open_after: 2,
            close_after: 2,
            rules,
        },
        max_invalid: 0,
        max_nulls: 0,
        max_replacement_shape: None,
        hold_on_review: matches!(gate, Gate::Shape | Gate::NoisyStrict),
    }
}

#[derive(Debug, Default)]
struct Score {
    coverage: u64,
    benign_holds: u64,
    benign_rejects: u64,
    false_promo_blocks: u64,
    dangerous: [u64; 3],
    bad_blocked: u64,
    warnings: u64,
}

impl Score {
    fn log(&mut self, fault: Fault, blocked: bool, rejected: bool, warned: bool) {
        if !blocked {
            self.warnings += u64::from(warned);
            match fault {
                Fault::Small => self.dangerous[0] += 1,
                Fault::Broad => self.dangerous[1] += 1,
                Fault::Swap => self.dangerous[2] += 1,
                _ => (),
            }
        } else if fault.harmful() {
            self.bad_blocked += 1;
        } else {
            self.benign_rejects += u64::from(rejected);
            self.benign_holds += u64::from(!rejected);
            self.false_promo_blocks +=
                u64::from(matches!(fault, Fault::Promotion | Fault::Premium));
        }
    }

    fn report(&self, gate: Gate) {
        let false_blocks = self.benign_holds + self.benign_rejects;
        let missed = self.dangerous.iter().sum::<u64>();
        let interruptions = false_blocks + self.bad_blocked + missed;
        let owner_min = 10 * false_blocks + 20 * self.bad_blocked + 50 * missed;
        let stale_min = 5 * self.coverage + 15 * false_blocks + 35 * self.bad_blocked;
        println!(
            "{gate:?} coverage={} benign_hold={} benign_reject={} promo_block={} bad_block={} passed_small_broad_swap={:?} warnings={} interruptions={interruptions} owner_min={owner_min} stale_min={stale_min} bad_visible_min={}",
            self.coverage,
            self.benign_holds,
            self.benign_rejects,
            self.false_promo_blocks,
            self.bad_blocked,
            self.dangerous,
            self.warnings,
            45 * missed
        );
    }
}

fn simulate(premium: bool) -> Result<[Score; 6]> {
    let mut scores: [Score; 6] = Default::default();
    for slot in 0..100 {
        let fault = match Fault::from_slot(slot) {
            Fault::Promotion if premium => Fault::Premium,
            f => f,
        };
        for replicate in 0..100 {
            let seed = 100 + slot * 100 + replicate;
            let (data, exact, noisy) = generate(seed, fault);
            ensure!(fault.harmful() == (exact > 0));
            let mut audit = Audit {
                revision: Revision {
                    dataset: "orders".into(),
                    scope: format!("trial-{seed}"),
                    base_revision: "prior".into(),
                    base_generation: 7,
                    candidate_revision: "staged".into(),
                    candidate_digest: format!("synthetic-{seed}"),
                },
                tick: 8,
                expected_rows: N as u64,
                contract: Contract {
                    mode: Mode::Append,
                    fields: vec![],
                    limits: BTreeMap::new(),
                },
                checks: BTreeMap::new(),
                profiles: BTreeMap::from([(SERIES.into(), data)]),
            };
            for (gate, score) in GATES.into_iter().zip(&mut scores) {
                if gate == Gate::Publish {
                    score.log(fault, false, false, false);
                    continue;
                }
                let layout = &audit.profiles[SERIES].candidate.layout;
                audit.contract.fields = vec![field(gate, layout)];
                audit.contract.limits = BTreeMap::from([("duplicate_keys".into(), 0)]);
                audit.checks = audit.contract.limits.clone();
                if gate != Gate::Shape {
                    audit.contract.limits.insert("ledger".into(), 0);
                    audit.checks.insert(
                        "ledger".into(),
                        if gate == Gate::Exact { exact } else { noisy },
                    );
                }
                if [12, 83].contains(&replicate) {
                    audit.profiles.get_mut(SERIES).unwrap().candidate.complete = false;
                    let saved = std::mem::take(&mut audit.checks);
                    ensure!(audit.run()?.verdict == "hold");
                    score.coverage += 1;
                    audit.profiles.get_mut(SERIES).unwrap().candidate.complete = true;
                    audit.checks = saved;
                }
                let decision = audit.run()?;
                score.log(
                    fault,
                    decision.verdict != "pass",
                    decision.verdict == "reject",
                    !decision.warnings.is_empty(),
                );
            }
        }
    }
    Ok(scores)
}
fn main() -> Result<()> {
    for premium in [false, true] {
        println!("premium={premium}");
        for (gate, score) in GATES.into_iter().zip(simulate(premium)?) {
            ensure!(score.bad_blocked + score.dangerous.iter().sum::<u64>() == 500);
            score.report(gate);
        }
    }
    Ok(())
}

#[test]
fn shared_fault_and_stale_prices_affect_the_control() {
    let (_, exact, noisy) = generate(100, Fault::Swap);
    assert_eq!((exact, noisy), (2, 0));
    let (_, exact, noisy) = generate(101, Fault::Promotion);
    assert_eq!((exact, noisy), (0, N as u64));
    let (_, exact, noisy) = generate(120, Fault::Broad);
    assert_eq!((exact, noisy), (200, 200));
}

#[test]
fn indistinguishable_inputs_require_independent_evidence() {
    let (allowed, a, b) = generate(112, Fault::Premium);
    let (bad, c, d) = generate(112, Fault::Broad);
    assert_eq!((a, b, c, d), (0, 0, 200, 0));
    assert_eq!(allowed.candidate.counts, bad.candidate.counts);
}
