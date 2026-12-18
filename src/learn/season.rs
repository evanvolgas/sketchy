//! Search only the trusted prefix. Freeze forecasts on its first half, then
//! require a large reduction in forecast error in both remaining quarters.
use crate::{Counts, Signal, Window, compare_validated_layout};
use anyhow::{Context, Result, ensure};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub(super) struct Season {
    pub period: u64,
    max_period: usize,
    fit_windows: usize,
    validation_windows: [usize; 2],
    supporting_signals: Vec<Gain>,
}

#[derive(Debug, Serialize)]
struct Gain {
    signal: Signal,
    /// Fractional reduction in absolute error versus one pooled reference.
    error_reduction: [f64; 2],
}

fn errors(windows: &[Window], signals: &[Signal], period: usize) -> Result<Vec<[f64; 2]>> {
    let layout = &windows[0].layout;
    let fit = windows.len() / 2;
    // Relative positions preserve matching phases for any starting tick.
    let mut slots = vec![(Counts::empty(layout), 0); period];
    for (i, w) in windows[..fit].iter().enumerate() {
        let (counts, n) = &mut slots[i % period];
        *counts = counts.merge_validated_layout(&w.counts, layout)?;
        *n += 1;
    }
    let mut sums = vec![[0.; 2]; signals.len()];
    for (i, w) in windows.iter().enumerate().skip(fit) {
        let (counts, n) = &slots[i % period];
        let e = compare_validated_layout(layout, counts, *n, &w.counts)?;
        let block = usize::from(i >= fit + (windows.len() - fit) / 2);
        for (&signal, sum) in signals.iter().zip(&mut sums) {
            sum[block] += signal
                .measure(&e, 1)
                .context("unsupported seasonal signal")?
                .abs();
        }
    }
    Ok(sums)
}

pub(super) fn discover(windows: &[Window], signals: &[Signal], min_rows: u64) -> Result<Season> {
    let n = windows.len();
    let distribution = signals
        .iter()
        .any(|s| matches!(s, Signal::Shape | Signal::Tail));
    ensure!(
        n >= 12
            && min_rows > 0
            && windows.iter().all(|w| w.complete
                && w.counts.rows() >= min_rows
                && (!distribution || w.counts.valid() >= min_rows))
            && windows
                .windows(2)
                .all(|w| w[0].tick.checked_add(1) == Some(w[1].tick)),
        "season discovery needs at least 12 consecutive, supported windows"
    );
    let flat = errors(windows, signals, 1)?;
    let validation = n - n / 2;
    let mut best = Season {
        period: 1,
        max_period: (n / 6).min(168),
        fit_windows: n / 2,
        validation_windows: [validation / 2, validation.div_ceil(2)],
        supporting_signals: vec![],
    };
    let mut best_score = 0.;
    for period in 2..=best.max_period {
        let seasonal = errors(windows, signals, period)?;
        let mut support = Vec::new();
        let mut score = 0.;
        for ((&signal, base), loss) in signals.iter().zip(&flat).zip(seasonal) {
            // A flat series has nothing to explain. Ignore rounding noise.
            if base.iter().any(|&v| v <= 1e-12 * n as f64) {
                continue;
            }
            let gain = std::array::from_fn(|i| 1. - loss[i] / base[i]);
            let weaker = gain[0].min(gain[1]);
            if weaker >= 0.5 {
                support.push(Gain {
                    signal,
                    error_reduction: gain,
                });
                score += weaker;
            }
        }
        // Multiples of a real period often fit almost equally well, at the
        // expense of fewer training examples per slot. Prefer the shorter fit.
        if score > best_score * 1.1 {
            best.period = period as u64;
            best.supporting_signals = support;
            best_score = score;
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Layout;

    fn history(n: usize, low: impl Fn(usize) -> u64) -> Vec<Window> {
        (0..n)
            .map(|i| Window {
                tick: 11 + i as u64,
                series: "prices".into(),
                layout: Layout {
                    column: "price".into(),
                    cuts: vec![5.],
                    levels: vec![],
                },
                complete: true,
                counts: Counts {
                    bins: vec![low(i), 1000 - low(i)],
                    nulls: 0,
                    invalid: 0,
                },
            })
            .collect()
    }

    fn period(windows: &[Window]) -> u64 {
        discover(windows, &[Signal::Shape], 100).unwrap().period
    }

    #[test]
    fn finds_weekly_shape_and_ignores_aliases_and_unrequested_signals() {
        let w = history(127, |i| if i % 7 < 5 { 100 } else { 700 });
        assert_eq!(period(&w), 7);
        assert_eq!(
            discover(&w, &[Signal::Nulls, Signal::Volume], 100)
                .unwrap()
                .period,
            1
        );
    }

    #[test]
    fn flat_trend_noise_and_disappearing_cycle_fall_back_to_one() {
        assert_eq!(period(&history(84, |_| 100)), 1);
        assert_eq!(period(&history(84, |i| i as u64 * 10)), 1);
        assert_eq!(period(&history(84, |i| (i * i * 37 % 997) as u64)), 1);
        assert_eq!(
            period(&history(84, |i| if i < 63 && i % 7 < 5 {
                100
            } else {
                700
            })),
            1
        );
    }

    #[test]
    fn no_cycle_from_missing_or_insufficient_evidence() {
        let mut w = history(42, |i| if i % 7 < 5 { 100 } else { 700 });
        assert_eq!(period(&w), 7);
        assert!(discover(&w, &[Signal::Shape], 1001).is_err());
        w.remove(5);
        assert!(discover(&w, &[Signal::Shape], 100).is_err());
    }
}
