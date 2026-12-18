use serde_json::json;
use sketchy::{
    Counts, Layout, Monitor, Policy, Window,
    calibration::{Calibration, Costs, Interval, evaluate},
    compare,
};

fn base() -> Policy {
    serde_json::from_value(json!({
        "series":"payments.v1","layout":{"column":"price","cuts":[10]},
        "train":1,"period":1,"min_rows":20,"open_after":2,"close_after":2,
        "rules":[
            {"signal":"nulls","threshold":0.1,"urgent_threshold":0.4,"action":"incident"},
            {"signal":"invalid","threshold":0.1,"action":"incident"},
            {"signal":"volume","threshold":0.5,"action":"review"},
            {"signal":"tail","threshold":0.2,"action":"review"}
        ]
    }))
    .unwrap()
}
fn w(tick: u64, nulls: u64) -> Window {
    let p = base();
    Window {
        tick,
        complete: true,
        series: p.series,
        layout: p.layout,
        counts: Counts {
            bins: vec![100 - nulls, 0],
            invalid: 0,
            nulls,
        },
    }
}
fn costs() -> Costs {
    Costs {
        miss: 10.,
        false_open: 1.,
        false_active_tick: 0.1,
        late_tick: 0.25,
    }
}

#[test]
fn numeric_edges_and_exclusions() {
    let layout: Layout = serde_json::from_value(json!({"column":"v","cuts":[0,5]})).unwrap();
    let counts = layout
        .profile(&b"v,id\n-1,1\n-0,2\n4,3\n5,4\n,5\nNaN,6\ninf,7\nabc,8\n"[..])
        .unwrap();
    assert_eq!(
        counts,
        Counts {
            bins: vec![1, 2, 1],
            nulls: 1,
            invalid: 3
        }
    );
    assert!(layout.profile(&b"v,v\n1,2\n"[..]).is_err());
    assert!(layout.profile(&b"wrong\n1\n"[..]).is_err());
    assert!(layout.profile(&b"v,id\n1\n"[..]).is_err());
}
#[test]
fn category_other_is_not_null() {
    let layout: Layout = serde_json::from_value(json!({"column":"v","levels":["A","B"]})).unwrap();
    let a = layout.profile(&b"v\nA\nA\nB\nB\n"[..]).unwrap();
    let b = layout
        .profile(&b"v,id\nA,1\na,2\nB,3\nOTHER,4\n,5\n"[..])
        .unwrap();
    let e = compare(&layout, &a, 1, &b).unwrap();
    assert_eq!(e.shape, Some(0.5));
    assert_eq!(e.peak_bin, Some(2));
    assert_eq!(e.nulls, Some(0.2));
    assert_eq!(e.tail, None);
}
#[test]
fn merge_equivalent_to_exact_histogram_and_overflow_rejected() {
    let layout = base().layout;
    let a = layout.profile(&b"price,id\n1,1\n,2\n"[..]).unwrap();
    let b = layout.profile(&b"price,id\n10,3\nno,4\n"[..]).unwrap();
    let ab = layout
        .profile(&b"price,id\n1,1\n,2\n10,3\nno,4\n"[..])
        .unwrap();
    assert_eq!(a.merge(&b, &layout).unwrap(), ab);
    assert_eq!(b.merge(&a, &layout).unwrap(), ab);
    let huge = Counts {
        nulls: 1 << 53,
        ..Counts::empty(&layout)
    };
    assert!(a.merge(&huge, &layout).is_err());
    assert!(
        compare(
            &layout,
            &Counts {
                nulls: u64::MAX,
                ..a
            },
            1,
            &b
        )
        .is_err()
    );
}
#[test]
fn gaps_unsupported_and_missing_do_not_resolve() {
    let mut m = Monitor::new(base()).unwrap();
    assert_eq!(m.observe(w(0, 0)).unwrap().status, "training");
    assert!(!m.observe(w(1, 16)).unwrap().incident);
    let gap = m.observe(w(3, 16)).unwrap();
    assert!(gap.gap && !gap.incident);
    assert_eq!(
        m.observe(w(4, 16)).unwrap().transition.as_deref(),
        Some("opened")
    );
    assert!(m.observe(w(5, 0)).unwrap().incident);
    let mut empty = w(6, 0);
    empty.counts = Counts::empty(&empty.layout);
    let d = m.observe(empty).unwrap();
    assert!(d.incident);
    assert_eq!(d.evidence.unwrap().volume, Some(-1.));
    assert!(m.observe(w(7, 0)).unwrap().incident);
    let d = m
        .observe(Window {
            complete: false,
            ..w(8, 0)
        })
        .unwrap();
    assert!(d.incident && d.evidence.is_none());
    assert!(m.observe(w(9, 0)).unwrap().incident);
    assert!(m.observe(w(10, 9)).unwrap().incident);
    assert!(m.observe(w(11, 0)).unwrap().incident);
    assert_eq!(
        m.observe(w(12, 0)).unwrap().transition.as_deref(),
        Some("resolved")
    );
}
#[test]
fn no_combining_unrelated_breaches_and_no_duplicate_credit() {
    let mut m = Monitor::new(base()).unwrap();
    m.observe(w(1, 0)).unwrap();
    assert!(!m.observe(w(2, 11)).unwrap().incident);
    assert!(m.observe(w(2, 11)).is_err());
    let mut invalid = w(3, 0);
    invalid.counts.invalid = 30;
    assert!(!m.observe(invalid).unwrap().incident);
    let mut other = w(4, 25);
    other.layout.cuts[0] = 5.;
    assert!(m.observe(other).is_err());
    assert!(!m.observe(w(4, 11)).unwrap().incident);
    let d = m.observe(w(5, 100)).unwrap();
    assert!(d.incident && d.signals[0].urgent && d.evidence.unwrap().shape.is_none());
}
#[test]
fn seasonal_reference_does_not_absorb_outliers() {
    let mut p = base();
    p.period = 2;
    let mut m = Monitor::new(p).unwrap();
    m.observe(w(0, 0)).unwrap();
    m.observe(w(1, 20)).unwrap();
    for t in 2..20 {
        let d = m.observe(w(t, if t % 2 == 1 { 30 } else { 10 })).unwrap();
        assert!(d.signals[0].breached);
        assert_eq!(
            d.evidence.unwrap().reference.nulls,
            if t % 2 == 1 { 20 } else { 0 }
        );
    }
}
#[test]
fn calibration_charges_for_missing_and_repeated_events() {
    let windows = vec![
        w(0, 0),
        w(1, 50),
        w(2, 0),
        w(3, 0),
        w(4, 50),
        w(10, 0),
        w(11, 0),
    ];
    let labels = vec![
        Interval {
            signal: None,
            first: 1,
            last: 5,
        },
        Interval {
            signal: None,
            first: 8,
            last: 9,
        },
    ];
    let s = evaluate(&base(), &windows, &labels, costs()).unwrap();
    assert_eq!(
        (
            s.matched,
            s.missed,
            s.false_opens,
            s.false_active_ticks,
            s.unavailable_ticks
        ),
        (1, 1, 1, 3, 6)
    );
    let mut c = Calibration {
        windows,
        labels,
        costs: costs(),
        candidates: vec![base()],
        max_false_opens: 1,
        max_misses: 0,
    };
    assert_eq!(c.run().unwrap().selected, None);
    c.max_misses = 1;
    assert_eq!(c.run().unwrap().selected, Some(0));
    c.labels.reverse();
    assert!(c.run().is_err());
}
#[test]
fn refuses_invalid_layout_and_threshold() {
    for cuts in [vec![1., 1.], vec![2., 1.], vec![f64::NAN], vec![]] {
        let mut p = base();
        p.layout.cuts = cuts;
        assert!(Monitor::new(p).is_err());
    }
    let mut p = base();
    p.rules[0].urgent_threshold = Some(0.09);
    assert!(Monitor::new(p).is_err());
}

#[test]
fn discover_numeric_reference_without_alert_configuration() {
    let d = sketchy::operations::invoke(
        "describe",
        json!({"column":"x","csv":"x,y\n-10,a\n1,b\n1,c\n,4\ntext,5\n100,6\n"}),
    )
    .unwrap();
    assert_eq!(d["quantiles"]["p50"], 1.);
    assert_eq!(d["valid"], 4);
    assert_eq!(d["invalid"], 1);
    assert_eq!(d["nulls"], 1);
    assert_eq!(d["bins"], json!([0, 1, 2, 1]));
    let empty = sketchy::describe(&b"x\nNaN\n"[..], "x").unwrap();
    assert!(empty["layout"].is_null());
}

#[test]
fn require_evidence_on_both_sides_for_selection() {
    let mut p = base();
    p.train = 500;
    let mut c = Calibration {
        candidates: vec![p],
        windows: vec![w(0, 0), w(1, 50), w(2, 0)],
        labels: vec![Interval {
            signal: None,
            first: 1,
            last: 1,
        }],
        costs: costs(),
        max_false_opens: 1,
        max_misses: 1,
    };
    assert_eq!(c.run().unwrap().selected, None);
    c.candidates[0].train = 1;
    assert_eq!(c.run().unwrap().selected, Some(0));
    c.windows.pop();
    assert_eq!(c.run().unwrap().selected, None);
}

#[test]
fn surface_new_causes_and_urgent_escalation_inside_an_incident() {
    let mut m = Monitor::new(base()).unwrap();
    m.observe(w(0, 0)).unwrap();
    m.observe(w(1, 20)).unwrap();
    let mut invalid = w(2, 20);
    invalid.counts.invalid = 30;
    let d = m.observe(invalid.clone()).unwrap();
    assert_eq!(d.signals[0].transition, Some("opened"));
    let d = m.observe(Window { tick: 3, ..invalid }).unwrap();
    assert!(d.incident && d.transition.is_none());
    assert_eq!(d.signals[1].transition, Some("opened"));
    assert_eq!(
        m.observe(w(4, 60)).unwrap().signals[0].transition,
        Some("escalated")
    );
    assert_eq!(m.observe(w(5, 60)).unwrap().signals[0].transition, None);
}
#[test]
fn volume_reference_includes_null_rows() {
    let mut p = base();
    p.rules.retain(|r| r.signal == sketchy::Signal::Volume);
    let mut m = Monitor::new(p).unwrap();
    assert_eq!(m.observe(w(0, 99)).unwrap().status, "training");
    assert_eq!(
        m.observe(w(1, 100)).unwrap().evidence.unwrap().volume,
        Some(0.)
    );
}

#[test]
fn calibration_rejects_inconsistent_training_and_contaminated_reference() {
    let mut p = base();
    p.train = 2;
    let mut c = Calibration {
        candidates: vec![base(), p],
        windows: vec![w(0, 0), w(1, 30), w(2, 0), w(3, 70), w(4, 0)],
        labels: vec![
            Interval {
                signal: None,
                first: 1,
                last: 1,
            },
            Interval {
                signal: None,
                first: 3,
                last: 3,
            },
        ],
        costs: costs(),
        max_false_opens: 2,
        max_misses: 2,
    };
    assert!(c.run().is_err());
    c.candidates.remove(0);
    let result = c.run().unwrap();
    assert_eq!(result.scores[0].labeled_training_ticks, 1);
    assert_eq!(result.selected, None);
}
#[test]
fn batch_binds_the_order_and_horizon() {
    use sketchy::operations::invoke;
    let mut b = base();
    b.series = "payments.other".into();
    b.layout.column = "other".into();
    let mut args = json!({"plan":{"relation":"orders","dialect":"postgres","tick_column":"t"},"tick":2,"policies":[base(),b]});
    args["plan_id"] = invoke("sql_batch", args.clone()).unwrap()["plan_id"].clone();
    args["row"] = json!([10, 0, 0, 10, 0, 0, 0, 0, 10]);
    args["complete"] = json!(true);
    assert!(invoke("sql_batch", args.clone()).is_ok());
    args["policies"].as_array_mut().unwrap().reverse();
    assert!(invoke("sql_batch", args).is_err());
}
#[test]
fn checked_stream_rejects_clean_prefix() {
    let contents = include_bytes!("../examples/stream.jsonl");
    for expected in [3, 4, 5] {
        let p = serde_json::from_str(include_str!("../examples/stream-policy.json")).unwrap();
        assert_eq!(
            sketchy::stream::run_checked(p, 2, Some(expected), &contents[..], std::io::sink())
                .is_ok(),
            expected == 4
        );
    }
}
#[test]
fn known_failure_does_not_reward_a_coincident_volume_alarm() {
    let mut p = base();
    p.open_after = 1;
    p.rules.retain(|r| r.signal == sketchy::Signal::Volume);
    p.rules[0].action = sketchy::Action::Incident;
    let mut sale = w(1, 60);
    sale.counts.bins[0] = 115;
    let labels = [Interval {
        first: 1,
        last: 1,
        signal: Some(sketchy::Signal::Nulls),
    }];
    let score = evaluate(&p, &[w(0, 0), sale, w(2, 0)], &labels, costs()).unwrap();
    assert_eq!((score.matched, score.false_opens, score.missed), (0, 1, 1));
}
#[test]
fn shape_warmup_never_blocks_volume_and_never_scores_itself() {
    let mut p = base();
    p.open_after = 1;
    p.rules[2].action = sketchy::Action::Incident;
    let mut m = Monitor::new(p).unwrap();
    let first = m.observe(w(0, 98)).unwrap();
    assert_eq!(first.valid_trained, Some(0));
    let empty = Window {
        counts: Counts::empty(&base().layout),
        ..w(1, 0)
    };
    assert!(m.observe(empty).unwrap().incident);
    let fitting = m.observe(w(2, 0)).unwrap();
    assert!(fitting.learning && fitting.evidence.unwrap().tail.is_none());
    let e = m.observe(w(3, 0)).unwrap().evidence.unwrap();
    assert_eq!(e.distribution_reference.unwrap().nulls, 0);
    assert_eq!(e.reference.nulls, 98);
}

#[test]
fn share_differences_survive_rounding_near_one() {
    use sketchy::{Counts, Layout, compare};
    let n = 1u64 << 52;
    let layout = Layout {
        column: "price".into(),
        cuts: vec![1.],
        levels: vec![],
    };
    let counts = |a| Counts {
        bins: vec![a, 1],
        nulls: 0,
        invalid: 0,
    };
    let evidence = compare(&layout, &counts(n - 1), 1, &counts(n)).unwrap();
    let expected = 1. / (n as f64 * (n + 1) as f64);
    assert_eq!(evidence.shape, Some(expected));
    assert_eq!(evidence.tail, Some(-expected));
    assert_eq!(evidence.largest_change.unwrap().delta_pp, 100. * expected);
}

#[test]
fn csv_rejects_corruption_outside_the_monitored_column() {
    let layout = base().layout;
    // An unterminated note used to absorb all subsequent missing prices.
    let lost = format!(
        "day,price,note\n0,1,\"unfinished\n{}",
        "1,,missing\n".repeat(36)
    );
    for input in [
        lost.as_str(),
        "day,price,\"note\n1,2,ok\n",
        "day,price,note\n1,2,in\"side\n",
        "day,price,note\n1,2,\"ok\"suffix\n",
    ] {
        assert!(layout.profile(input.as_bytes()).is_err());
        assert!(sketchy::describe(input.as_bytes(), "price").is_err());
        let err = sketchy::learn::learn_csv(input.as_bytes(), "s", "day", "price", json!({}))
            .unwrap_err();
        assert!(err.to_string().contains("CSV"), "{err}");
    }
}

#[test]
fn csv_quotes_survive_fragmented_reads_and_embedded_records() {
    use std::io::{self, Read};
    struct Short<'a>(&'a [u8], usize);
    impl Read for Short<'_> {
        fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
            let n = self.1.min(dst.len());
            self.0.read(&mut dst[..n])
        }
    }
    let text = "\u{feff}\"price\",note\r\n1,\"a,\"\"b\"\"\r\nc\"\n\r\n,雪\r11,\"\"";
    for chunk in 1..=text.len() {
        let got = base()
            .layout
            .profile(Short(text.as_bytes(), chunk))
            .unwrap();
        assert_eq!(got.bins, [1, 1]);
        assert_eq!((got.nulls, got.invalid), (1, 0));
        let bad = &text.as_bytes()[..text.len() - 1];
        assert!(base().layout.profile(Short(bad, chunk)).is_err());
    }
}
