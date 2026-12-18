use serde_json::json;
use sketchy::mix::{Breakdown, Group, Mix, Period};

fn window(data: &[(&str, u64, u64)]) -> Period {
    let groups = data
        .iter()
        .map(|&(id, events, trials)| Group {
            id: id.into(),
            events,
            trials,
        })
        .collect();
    Period {
        complete: true,
        events: data.iter().map(|v| v.1).sum(),
        trials: data.iter().map(|v| v.2).sum(),
        groups,
    }
}
fn example() -> Mix {
    Mix {
        min_trials: 10,
        reference: window(&[("a", 1, 10), ("b", 45, 90)]),
        current: window(&[("a", 18, 90), ("b", 6, 10)]),
    }
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} vs {b}");
}
fn check_totals(b: &Breakdown) {
    close(
        b.delta_pp,
        b.within_pp.unwrap_or_default() + b.mix_pp.unwrap_or_default() + b.unresolved_pp,
    );
    close(
        b.delta_pp,
        b.groups
            .iter()
            .map(|g| {
                g.within_pp.unwrap_or_default() + g.mix_pp.unwrap_or_default() + g.unresolved_pp
            })
            .sum(),
    );
}

#[test]
fn simpson_reversal_in_both_directions() {
    for sign in [1., -1.] {
        let mut data = example();
        if sign < 0. {
            std::mem::swap(&mut data.current, &mut data.reference);
        }
        let b = data.run().unwrap();
        assert_eq!(b.reversal, Some(true));
        close(b.delta_pp, sign * -22.);
        close(b.within_pp.unwrap(), sign * 10.);
        close(b.mix_pp.unwrap(), sign * -32.);
        close(b.reference_coverage, 1.);
        close(b.current_coverage, 1.);
        close(b.unresolved_pp, 0.);
        check_totals(&b);
    }
}
#[test]
fn changes_can_cancel_at_both_levels() {
    let b = Mix {
        min_trials: 10,
        reference: window(&[("a", 10, 50), ("b", 20, 50)]),
        current: window(&[("b", 25, 50), ("a", 5, 50)]),
    }
    .run()
    .unwrap();
    close(b.delta_pp, 0.);
    close(b.within_pp.unwrap(), 0.);
    close(b.absolute_within_pp.unwrap(), 10.);
    assert_eq!(b.reversal, Some(false));
    assert_eq!(b.groups[0].id, "a");
    close(b.groups[0].within_pp.unwrap(), -5.);
    close(b.groups[1].within_pp.unwrap(), 5.);
    check_totals(&b);
}

#[test]
fn unsupported_groups_stay_in_the_denominator() {
    let b = Mix {
        min_trials: 5,
        reference: window(&[("a", 4, 40), ("lost", 45, 50), ("thin", 5, 10)]),
        current: window(&[("a", 24, 120), ("new", 0, 79), ("thin", 1, 1)]),
    }
    .run()
    .unwrap();
    close(b.reference_coverage, 0.4);
    close(b.current_coverage, 0.6);
    close(b.within_pp.unwrap(), 5.);
    assert_eq!(b.reversal, None);
    assert_eq!(b.groups[0].id, "lost");
    for (id, status) in [("lost", "lost"), ("new", "new"), ("thin", "sparse")] {
        let row = b.groups.iter().find(|row| row.id == id).unwrap();
        assert_eq!(row.status, status);
        assert!(row.within_pp.is_none() && row.mix_pp.is_none());
        assert_eq!(row.reference.is_none(), status == "new");
        assert_eq!(row.current.is_none(), status == "lost");
    }
    check_totals(&b);
}
#[test]
fn no_overlap_is_not_evidence_of_stability() {
    let b = Mix {
        min_trials: 5,
        reference: window(&[("a", 0, 50)]),
        current: window(&[("b", 50, 50)]),
    }
    .run()
    .unwrap();
    close(b.unresolved_pp, 100.);
    assert_eq!(
        (b.reversal, b.within_pp, b.mix_pp, b.absolute_within_pp),
        (None, None, None, None)
    );
    check_totals(&b);
}
#[test]
fn valid_counts_and_coverage_required() {
    let mut data = example();
    data.reference.complete = false;
    assert!(data.run().is_err());
    let mut data = example();
    data.current.trials += 1;
    assert!(data.run().is_err());
    let mut data = example();
    data.reference.events += 1;
    assert!(data.run().is_err());
    let mut data = example();
    data.min_trials = 0;
    assert!(data.run().is_err());
    for bad in [
        window(&[("dup", 1, 5), ("dup", 4, 5)]),
        window(&[("a", 11, 10)]),
        window(&[("", 0, 1)]),
        window(&[("a", 1, 4), ("b", 0, 0)]),
        window(&[("a", 0, 1 << 53)]),
        window(&[]),
    ] {
        assert!(
            Mix {
                reference: bad,
                ..example()
            }
            .run()
            .is_err()
        );
    }
    assert!(
        serde_json::from_value::<Group>(json!({"id":"a","events":1,"trials":1,"event":0})).is_err()
    );
}

#[test]
fn unequal_populations_conserve_the_change_even_when_support_is_partial() {
    for n in 1..=8 {
        for m in 1..=8 {
            for threshold in [1, 4, 6, 10] {
                let b = Mix {
                    min_trials: threshold,
                    reference: window(&[("x", n / 2, n), ("y", n, m + n), ("z", 0, 1)]),
                    current: window(&[("x", m / 3, m), ("y", m, m + n)]),
                }
                .run()
                .unwrap();
                check_totals(&b);
            }
        }
    }
}
