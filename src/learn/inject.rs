//! Deterministic faults on completed histograms. Real observations stay intact.
use crate::{Signal, Window};

/// Round cumulative counts to the nearest row. This preserves the total even
/// when many bins have just one row, and avoids floating-point allocation drift.
fn rescale<'a>(cells: impl IntoIterator<Item = &'a mut u64>, from: u64, to: u64) {
    let mut numerator = u128::from(from / 2);
    let mut allocated = 0;
    for cell in cells {
        numerator += u128::from(*cell) * u128::from(to);
        let cumulative = (numerator / u128::from(from)) as u64;
        *cell = cumulative - allocated;
        allocated = cumulative;
    }
    debug_assert_eq!(allocated, to);
}

/// Severity is a fraction of valid rows for shape and tail, all rows otherwise.
/// Reverse moves mass to the first bin or drops volume. Other faults only rise.
/// An impossible fault or one rounding to zero is unavailable for evaluation.
pub(super) fn perturb(w: &Window, signal: Signal, severity: f64, reverse: bool) -> Option<Window> {
    if !w.complete || !severity.is_finite() || severity <= 0.0 {
        return None;
    }
    if severity > 1.0 && (signal != Signal::Volume || reverse) {
        return None;
    }
    w.layout.validate().ok()?;
    w.counts.validate(&w.layout).ok()?;
    if w.layout.cuts.is_empty() && matches!(signal, Signal::Tail | Signal::Invalid) {
        return None;
    }
    let valid = w.counts.valid();
    let rows = w.counts.rows();
    let population = match signal {
        Signal::Shape | Signal::Tail => valid,
        _ => rows,
    };
    let change = (severity * population as f64).round() as u64;
    if change == 0 {
        return None;
    }
    let mut out = w.clone();
    let c = &mut out.counts;
    match signal {
        Signal::Nulls | Signal::Invalid => {
            rescale(&mut c.bins, valid, valid.checked_sub(change)?);
            if signal == Signal::Nulls {
                c.nulls += change;
            } else {
                c.invalid += change;
            }
        }
        Signal::Shape | Signal::Tail => {
            let (target, donors) = if signal == Signal::Shape && reverse {
                c.bins.split_first_mut()?
            } else {
                c.bins.split_last_mut()?
            };
            let available = valid - *target;
            rescale(donors, available, available.checked_sub(change)?);
            *target += change;
        }
        Signal::Volume => {
            let to = if reverse {
                rows.checked_sub(change)?
            } else {
                rows.checked_add(change)?
            };
            let cells = c.bins.iter_mut().chain([&mut c.nulls, &mut c.invalid]);
            rescale(cells, rows, to);
        }
    }
    c.validate(&w.layout).ok()?;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Counts, Layout, compare};

    fn sample() -> Window {
        Window {
            series: "orders".into(),
            layout: Layout {
                column: "price".into(),
                cuts: vec![1., 2.],
                levels: vec![],
            },
            tick: 7,
            complete: true,
            counts: Counts {
                bins: vec![10, 20, 50],
                nulls: 15,
                invalid: 5,
            },
        }
    }

    #[test]
    fn faults_are_measured_in_the_requested_units() {
        let w = sample();
        for (signal, reverse, bins, nulls, invalid) in [
            (Signal::Nulls, false, [8, 15, 37], 35, 5),
            (Signal::Invalid, false, [8, 15, 37], 15, 25),
            (Signal::Volume, false, [12, 24, 60], 18, 6),
            (Signal::Volume, true, [8, 16, 40], 12, 4),
            (Signal::Shape, true, [26, 15, 39], 15, 5),
            (Signal::Shape, false, [5, 9, 66], 15, 5),
            (Signal::Tail, true, [5, 9, 66], 15, 5),
        ] {
            let out = perturb(&w, signal, 0.2, reverse).unwrap();
            assert_eq!(
                out.counts,
                Counts {
                    bins: bins.to_vec(),
                    nulls,
                    invalid
                }
            );
            let e = compare(&w.layout, &w.counts, 1, &out.counts).unwrap();
            let shift = match signal {
                Signal::Shape => e.shape,
                Signal::Tail => e.tail,
                Signal::Volume => e.volume.map(f64::abs),
                Signal::Nulls => e.nulls,
                Signal::Invalid => e.invalid,
            };
            assert!((shift.unwrap() - 0.2).abs() < 1e-12);
        }
    }

    #[test]
    fn skip_unrepresentable_faults() {
        let mut w = sample();
        assert!(perturb(&w, Signal::Tail, 0.4, false).is_none());
        assert!(perturb(&w, Signal::Nulls, 0.81, false).is_none());
        assert!(perturb(&w, Signal::Shape, 0.001, true).is_none());
        w.layout.cuts.clear();
        w.layout.levels = vec!["a".into(), "b".into()];
        assert!(perturb(&w, Signal::Tail, 0.1, false).is_none());
        assert!(perturb(&w, Signal::Invalid, 0.1, false).is_none());
        assert!(perturb(&w, Signal::Shape, 0.1, false).is_some());
        w.complete = false;
        assert!(perturb(&w, Signal::Shape, 0.1, false).is_none());
    }

    #[test]
    fn exact_at_capacity_and_deterministic() {
        let mut w = sample();
        w.counts.bins[0] = (1 << 52) - 90;
        let doubled = perturb(&w, Signal::Volume, 1.0, false).unwrap();
        assert_eq!(doubled.counts.rows(), 1 << 53);
        assert_eq!(doubled.counts.bins[0], (1 << 53) - 180);
        assert_eq!(
            doubled.counts,
            perturb(&w, Signal::Volume, 1.0, false).unwrap().counts
        );
        for severity in [f64::MAX, f64::NAN, 0.1] {
            assert!(perturb(&doubled, Signal::Volume, severity, false).is_none());
        }
        let empty = perturb(&doubled, Signal::Volume, 1.0, true).unwrap();
        assert_eq!(empty.counts.rows(), 0);
        assert!(perturb(&empty, Signal::Volume, 1.0, false).is_none());
        let saturated = perturb(
            &w,
            Signal::Nulls,
            w.counts.valid() as f64 / w.counts.rows() as f64,
            false,
        )
        .unwrap();
        assert_eq!(saturated.counts.valid(), 0);
        assert!(perturb(&saturated, Signal::Nulls, 0.1, false).is_none());
        w.counts.bins[0] = u64::MAX;
        assert!(perturb(&w, Signal::Volume, 1.0, true).is_none());
    }
}
