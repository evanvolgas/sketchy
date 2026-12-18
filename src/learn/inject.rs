//! Deterministic faults on completed histograms. Real observations stay intact.
use crate::{Counts, Signal, Window};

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
/// Alternate numeric directions. For category shifts cycle through feasible
/// targets including OTHER, spreading the early trials across large dictionaries.
/// An impossible fault or one rounding to zero is unavailable for evaluation.
pub(super) fn perturb_counts(
    w: &Window,
    signal: Signal,
    severity: f64,
    variant: usize,
) -> Option<Counts> {
    let reverse = !variant.is_multiple_of(2);
    if !w.complete || !severity.is_finite() || severity <= 0.0 {
        return None;
    }
    if severity > 1.0 && (signal != Signal::Volume || reverse) {
        return None;
    }
    // The learner validated this shared layout before preparing any trials.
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
    let mut c = w.counts.clone();
    // Work through references in label order so rounding and target selection
    // are stable under dictionary permutations. Never reorder the stored bins.
    let mut cells: Vec<_> = c.bins.iter_mut().enumerate().collect();
    if !w.layout.levels.is_empty() {
        cells.sort_unstable_by_key(|(i, _)| w.layout.levels.get(*i));
    }
    let counts = |(_, count)| count;
    match signal {
        Signal::Nulls | Signal::Invalid => {
            rescale(
                cells.into_iter().map(counts),
                valid,
                valid.checked_sub(change)?,
            );
            if signal == Signal::Nulls {
                c.nulls += change;
            } else {
                c.invalid += change;
            }
        }
        Signal::Shape | Signal::Tail => {
            let index = if !w.layout.levels.is_empty() {
                let mut targets: Vec<_> = (0..cells.len())
                    .filter(|&i| valid - *cells[i].1 >= change)
                    .collect();
                targets.sort_unstable_by_key(|i| i.reverse_bits());
                targets[variant.checked_rem(targets.len())?]
            } else if signal == Signal::Shape && reverse {
                0
            } else {
                cells.len() - 1
            };
            let (_, target) = cells.remove(index);
            let available = valid - *target;
            rescale(
                cells.into_iter().map(counts),
                available,
                available.checked_sub(change)?,
            );
            *target += change;
        }
        Signal::Volume => {
            let to = if reverse {
                rows.checked_sub(change)?
            } else {
                rows.checked_add(change)?
            };
            let cells = cells
                .into_iter()
                .map(counts)
                .chain([&mut c.nulls, &mut c.invalid]);
            rescale(cells, rows, to);
        }
    }
    c.validate(&w.layout).ok()?;
    Some(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Counts, Layout, compare};

    fn perturb(w: &Window, signal: Signal, severity: f64, variant: usize) -> Option<Window> {
        let counts = perturb_counts(w, signal, severity, variant)?;
        Some(Window {
            counts,
            ..w.clone()
        })
    }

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
        for (signal, variant, bins, nulls, invalid) in [
            (Signal::Nulls, 0, [8, 15, 37], 35, 5),
            (Signal::Invalid, 0, [8, 15, 37], 15, 25),
            (Signal::Volume, 0, [12, 24, 60], 18, 6),
            (Signal::Volume, 1, [8, 16, 40], 12, 4),
            (Signal::Shape, 1, [26, 15, 39], 15, 5),
            (Signal::Shape, 0, [5, 9, 66], 15, 5),
            (Signal::Tail, 1, [5, 9, 66], 15, 5),
        ] {
            let out = perturb(&w, signal, 0.2, variant).unwrap();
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
    fn category_shifts_preserve_labels_and_reach_every_target() {
        let mut w = sample();
        w.layout.cuts.clear();
        w.layout.levels = vec!["b".into(), "a".into()];
        let mut swapped = w.clone();
        swapped.layout.levels.swap(0, 1);
        swapped.counts.bins.swap(0, 1);
        let mut reached = [false; 3];
        for variant in 0..3 {
            for signal in [Signal::Shape, Signal::Nulls, Signal::Volume] {
                let a = perturb(&w, signal, 0.2, variant).unwrap();
                let mut b = perturb(&swapped, signal, 0.2, variant).unwrap();
                b.counts.bins.swap(0, 1);
                assert_eq!(a.counts, b.counts);
                if signal == Signal::Shape {
                    assert_eq!(a.layout, w.layout);
                    assert_eq!(a.counts.valid(), 80);
                    for (i, &n) in a.counts.bins.iter().enumerate() {
                        reached[i] |= n == w.counts.bins[i] + 16;
                    }
                }
            }
        }
        assert!(reached.into_iter().all(|hit| hit));
        w.counts.bins = vec![0, 80, 0];
        for variant in 0..3 {
            let out = perturb(&w, Signal::Shape, 1.0, variant).unwrap();
            assert_eq!(out.counts.valid(), 80);
            assert_eq!(out.counts.bins[1], 0);
        }
        w.counts.bins = vec![20, 40, 20];
        assert!(perturb(&w, Signal::Shape, 1.0, 0).is_none());
    }

    #[test]
    fn skip_unrepresentable_faults() {
        let mut w = sample();
        assert!(perturb(&w, Signal::Tail, 0.4, 0).is_none());
        assert!(perturb(&w, Signal::Nulls, 0.81, 0).is_none());
        assert!(perturb(&w, Signal::Shape, 0.001, 1).is_none());
        w.layout.cuts.clear();
        w.layout.levels = vec!["a".into(), "b".into()];
        assert!(perturb(&w, Signal::Tail, 0.1, 0).is_none());
        assert!(perturb(&w, Signal::Invalid, 0.1, 0).is_none());
        assert!(perturb(&w, Signal::Shape, 0.1, 0).is_some());
        w.complete = false;
        assert!(perturb(&w, Signal::Shape, 0.1, 0).is_none());
    }

    #[test]
    fn exact_at_capacity_and_deterministic() {
        let mut w = sample();
        w.counts.bins[0] = (1 << 52) - 90;
        let doubled = perturb(&w, Signal::Volume, 1.0, 0).unwrap();
        assert_eq!(doubled.counts.rows(), 1 << 53);
        assert_eq!(doubled.counts.bins[0], (1 << 53) - 180);
        assert_eq!(
            doubled.counts,
            perturb(&w, Signal::Volume, 1.0, 0).unwrap().counts
        );
        for severity in [f64::MAX, f64::NAN, 0.1] {
            assert!(perturb(&doubled, Signal::Volume, severity, 0).is_none());
        }
        let empty = perturb(&doubled, Signal::Volume, 1.0, 1).unwrap();
        assert_eq!(empty.counts.rows(), 0);
        assert!(perturb(&empty, Signal::Volume, 1.0, 0).is_none());
        let saturated = perturb(
            &w,
            Signal::Nulls,
            w.counts.valid() as f64 / w.counts.rows() as f64,
            0,
        )
        .unwrap();
        assert_eq!(saturated.counts.valid(), 0);
        assert!(perturb(&saturated, Signal::Nulls, 0.1, 0).is_none());
        w.counts.bins[0] = u64::MAX;
        assert!(perturb(&w, Signal::Volume, 1.0, 1).is_none());
    }
}
