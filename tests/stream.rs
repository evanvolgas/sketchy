use sketchy::{
    Counts, Monitor, Policy, Window,
    stream::{Aggregator, Frame, Payload, run},
};

fn policy() -> Policy {
    serde_json::from_str(include_str!("../examples/stream-policy.json")).unwrap()
}

fn frame(partition: usize, offset: u64, tick: u64, payload: Payload) -> Frame {
    let p = policy();
    Frame {
        series: p.series,
        layout: p.layout,
        partition,
        offset,
        tick,
        payload,
    }
}

fn batch(low: u64, high: u64) -> Payload {
    Payload::Batch(Counts {
        bins: vec![low, high],
        nulls: 0,
        invalid: 0,
    })
}

fn seal(rows: u64) -> Payload {
    Payload::Watermark { rows }
}

#[test]
fn example_runs_end_to_end_and_preserves_incident_through_missing_tick() {
    let mut out = Vec::new();
    run(
        policy(),
        2,
        &include_bytes!("../examples/stream.jsonl")[..],
        &mut out,
    )
    .unwrap();
    let windows: Vec<_> = std::str::from_utf8(&out)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Window>(line).unwrap())
        .collect();
    assert_eq!(windows.len(), 4);
    assert_eq!(windows[0].counts.bins, [16, 4]);
    assert_eq!(windows[1].counts.nulls, 4);
    assert_eq!(windows[1].counts.bins, [12, 4]);
    assert_eq!(windows[2].counts, windows[1].counts);
    assert!(!windows[3].complete);
    let mut m = Monitor::new(policy()).unwrap();
    let decisions: Vec<_> = windows.into_iter().map(|w| m.observe(w).unwrap()).collect();
    assert_eq!(decisions[0].status, "training");
    assert!(!decisions[1].incident);
    assert_eq!(decisions[2].transition.as_deref(), Some("opened"));
    assert_eq!(decisions[3].status, "incomplete");
    assert!(decisions[3].incident);
}

#[test]
fn partial_coverage_is_not_empty() {
    let mut a = Aggregator::new(policy(), 2).unwrap();
    assert!(a.accept(frame(0, 0, 0, batch(3, 1))).unwrap().is_none());
    assert!(a.accept(frame(0, 1, 0, seal(4))).unwrap().is_none());
    assert!(a.accept(frame(0, 2, 1, seal(0))).unwrap().is_none());
    let partial = a.accept(frame(1, 0, 0, Payload::Missing)).unwrap().unwrap();
    assert_eq!(partial.tick, 0);
    assert!(!partial.complete);
    assert_eq!(partial.counts, Counts::empty(&policy().layout));
    let empty = a.accept(frame(1, 1, 1, seal(0))).unwrap().unwrap();
    assert_eq!(empty.tick, 1);
    assert!(empty.complete);
    assert_eq!(empty.counts, partial.counts);
    a.finish().unwrap();
}

#[test]
fn reject_corruption_atomically_and_deduplicate_identical_frames() {
    let mut a = Aggregator::new(policy(), 2).unwrap();
    let first = frame(0, 0, 0, batch(2, 0));
    assert!(a.accept(first.clone()).unwrap().is_none());
    assert!(a.accept(frame(0, 2, 0, batch(0, 3))).is_err()); // offset gap
    assert!(a.accept(frame(0, 0, 0, batch(3, 0))).is_err()); // conflicting replay
    assert!(a.accept(frame(0, 0, 1, batch(2, 0))).is_err());
    assert!(a.accept(frame(0, 1, 1, seal(0))).is_err()); // skipped tick
    assert!(a.accept(frame(1, 0, 0, seal(2))).is_err()); // wrong partition row count
    assert!(a.accept(frame(0, 1, 0, batch(0, 3))).unwrap().is_none());
    assert!(a.accept(first).unwrap().is_none());
    assert!(a.accept(frame(0, 2, 0, seal(5))).unwrap().is_none());
    assert!(a.accept(frame(0, 3, 0, batch(1, 1))).is_err()); // behind partition watermark
    let finalizer = frame(1, 0, 0, seal(0));
    let w = a.accept(finalizer.clone()).unwrap().unwrap();
    assert_eq!(w.counts.bins, [2, 3]);
    assert!(a.accept(finalizer).unwrap().is_none()); // no duplicate window
    assert!(a.accept(frame(1, 1, 0, batch(1, 1))).is_err()); // behind global watermark
    a.finish().unwrap();
}

#[test]
fn old_replays_and_excessive_skew_stop_without_fabricating_coverage() {
    assert!(Aggregator::new(policy(), 0).is_err());
    assert!(Aggregator::new(policy(), 257).is_err());
    let mut a = Aggregator::new(policy(), 2).unwrap();
    for tick in 0..128 {
        assert!(a.accept(frame(0, tick, tick, seal(0))).unwrap().is_none());
    }
    assert!(a.accept(frame(0, 0, 0, seal(0))).is_err());
    assert!(a.accept(frame(0, 128, 128, batch(1, 1))).is_err());
    assert!(a.accept(frame(1, 0, 0, seal(0))).unwrap().is_some());
    assert!(a.accept(frame(0, 128, 128, batch(1, 1))).unwrap().is_none());
    assert!(a.finish().is_err());
}

#[test]
fn validate_series_layout_rows_and_input_size() {
    let mut a = Aggregator::new(policy(), 1).unwrap();
    let mut bad = frame(0, 0, 0, batch(0, 1));
    bad.series.push('2');
    assert!(a.accept(bad).is_err());
    let mut bad = frame(0, 0, 0, batch(0, 1));
    bad.layout.cuts[0] += 1.;
    assert!(a.accept(bad).is_err());
    assert!(a.accept(frame(1, 0, 0, seal(0))).is_err());
    assert!(
        a.accept(frame(
            0,
            0,
            0,
            Payload::Batch(Counts {
                bins: vec![0],
                nulls: 0,
                invalid: 0
            })
        ))
        .is_err()
    );
    assert!(
        a.accept(frame(0, 0, 0, batch(1 << 53, 0)))
            .unwrap()
            .is_none()
    );
    assert!(a.accept(frame(0, 1, 0, batch(0, 1))).is_err());
    assert!(a.accept(frame(0, 1, 0, seal(1 << 53))).unwrap().is_some());
    a.finish().unwrap();

    let mut out = Vec::new();
    for input in [
        vec![],
        vec![b' '; 128 * 1024 + 1],
        b"{}".to_vec(),
        serde_json::to_vec(&frame(0, 0, 0, batch(0, 1))).unwrap(),
    ] {
        assert!(run(policy(), 1, &input[..], &mut out).is_err());
        assert!(out.is_empty());
    }
}

#[test]
fn long_replay_matches_disjoint_offline_sums() {
    let mut a = Aggregator::new(policy(), 4).unwrap();
    let mut rng: u64 = 1111;
    let mut offset = [0; 4];
    for tick in 0..1000 {
        let mut expected = Counts::empty(&policy().layout);
        let mut rows = [0; 4];
        for id in (0..4).rev() {
            for _ in 0..2 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let delta = Counts {
                    bins: vec![rng % 73, rng % 19],
                    nulls: rng % 3,
                    invalid: rng % 5,
                };
                let f = frame(id, offset[id], tick, Payload::Batch(delta.clone()));
                assert!(a.accept(f.clone()).unwrap().is_none());
                if rng.is_multiple_of(7) {
                    assert!(a.accept(f).unwrap().is_none());
                }
                offset[id] += 1;
                rows[id] += delta.bins[0] + delta.bins[1] + delta.nulls + delta.invalid;
                expected.bins[0] += delta.bins[0];
                expected.bins[1] += delta.bins[1];
                expected.nulls += delta.nulls;
                expected.invalid += delta.invalid;
            }
        }
        for (id, seq) in offset.iter_mut().enumerate() {
            let w = a.accept(frame(id, *seq, tick, seal(rows[id]))).unwrap();
            *seq += 1;
            if id == 3 {
                let w = w.unwrap();
                assert_eq!(w.tick, tick);
                assert!(w.complete);
                assert_eq!(w.counts, expected);
            } else {
                assert!(w.is_none());
            }
        }
    }
    a.finish().unwrap();
}
