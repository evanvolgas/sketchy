use serde_json::json;
use sketchy::{
    Counts, Policy, Signal, Window,
    gradual::{Direction, Gradual},
};

fn request(nulls: &[u64]) -> Gradual {
    let policy: Policy = serde_json::from_value(json!({
        "series":"sales.v1","layout":{"column":"price","cuts":[5]},
        "period":1,"train":1,"open_after":1,"close_after":2,"min_rows":200,
        "rules":[{"signal":"nulls","threshold":0.04,"action":"review"}]
    }))
    .unwrap();
    let windows = nulls
        .iter()
        .enumerate()
        .map(|(tick, &n)| Window {
            series: policy.series.clone(),
            layout: policy.layout.clone(),
            tick: tick as u64,
            complete: true,
            counts: Counts {
                bins: vec![1000 - n, 0],
                nulls: n,
                invalid: 0,
            },
        })
        .collect();
    Gradual {
        policy,
        windows,
        signal: Signal::Nulls,
        direction: Direction::Increase,
        allowance: 0.005,
        threshold: 0.03,
        lookback: 12,
    }
}

#[test]
fn ramp_beats_static_while_transient_stays_below_review() {
    let r = request(&[50, 55, 60, 65, 70, 75, 75, 75]).run().unwrap();
    assert!(r.review_only);
    assert_eq!(r.static_breach_ticks, 0);
    assert_eq!(r.crossings.len(), 1);
    assert_eq!(r.crossings[0].tick, 4);
    assert_eq!(r.crossings[0].current_rows, 1000);
    assert_eq!(r.above_threshold_ticks, 4);
    let spike = request(&[50, 50, 950, 50, 50]).run().unwrap();
    assert_eq!(spike.static_breach_ticks, 1);
    assert!(spike.crossings.is_empty());
}

#[test]
fn evidence_cannot_bridge_missing_or_small_windows() {
    let mut q = request(&[50, 80, 80, 80, 80, 80, 80]);
    q.windows[2].complete = false;
    q.windows[4].counts.bins[0] = 1;
    q.windows[6].tick = 8;
    let report = q.run().unwrap();
    assert_eq!(report.missing_ticks, 2);
    assert_eq!(report.incomplete_ticks, 1);
    assert_eq!(report.insufficient_ticks, 1);
    assert_eq!(report.training_ticks, 1);
    assert_eq!(report.scored_ticks, 4);
    assert!(report.crossings.is_empty());
    let mut short = request(&[50, 90]);
    short.windows[1].complete = false;
    let r = short.run().unwrap();
    assert!(r.latest.is_none() && r.peak_score.is_none());
}

#[test]
fn seasonality_window_bound_and_rearming() {
    let mut q = request(&[50, 200, 70, 220, 85, 240, 50, 200, 70, 220]);
    q.policy.period = 2;
    q.lookback = 2;
    let r = q.run().unwrap();
    assert_eq!(
        r.crossings.iter().map(|c| c.tick).collect::<Vec<_>>(),
        vec![3, 9]
    );
    assert_eq!(r.crossings[1].since, Some(8));
    let mut q = request(&[50, 60, 60, 60, 60, 60, 60, 60]);
    q.lookback = 5;
    assert!(q.run().unwrap().crossings.is_empty());
}

#[test]
fn price_of_suppressing_correlated_noise() {
    for (threshold, weak, stronger) in [
        (0.03, Some(6), Some(3)),
        (0.06, Some(12), Some(6)),
        (0.09, None, Some(9)),
    ] {
        for (n, first) in [(60, weak), (65, stronger)] {
            let mut samples = vec![50];
            samples.extend(std::iter::repeat_n(n, 24));
            let mut q = request(&samples);
            q.threshold = threshold;
            let report = q.run().unwrap();
            assert_eq!(report.static_breach_ticks, 0);
            assert_eq!(report.crossings.first().map(|c| c.tick), first);
        }
    }
}

#[test]
fn signed_volume_and_valid_tail_support() {
    let mut vol = request(&[0, 0, 0]);
    vol.signal = Signal::Volume;
    vol.policy.rules[0].signal = vol.signal;
    vol.direction = Direction::Decrease;
    for w in &mut vol.windows[1..] {
        w.counts.bins[0] = 970;
    }
    let r = vol.run().unwrap();
    assert_eq!(r.crossings.len(), 1);
    assert!(r.crossings[0].delta < 0.);
    let mut tail = request(&[0, 900, 0, 0]);
    tail.signal = Signal::Tail;
    tail.policy.rules[0].signal = tail.signal;
    tail.windows[2].counts.bins = vec![700, 100];
    tail.windows[3].counts.bins = vec![900, 100];
    let r = tail.run().unwrap();
    assert_eq!(r.insufficient_ticks, 1);
    assert_eq!(r.crossings[0].tick, 3);
}

#[test]
fn tail_has_independent_valid_reference() {
    let mut q = request(&[950, 200, 0, 0]);
    q.signal = Signal::Tail;
    q.policy.rules[0].signal = q.signal;
    q.windows[2].counts.bins = vec![900, 100];
    q.windows[3].counts.bins = vec![900, 100];
    let r = q.run().unwrap();
    assert_eq!(r.training_ticks, 2);
    assert_eq!(r.crossings[0].reference_rows, 800);
    assert_eq!(r.crossings[0].current_rows, 1000);
}

#[test]
fn reject_unsigned_shape_and_invalid_replay() {
    let mut shape = request(&[0, 0]);
    shape.signal = Signal::Shape;
    shape.policy.rules[0].signal = shape.signal;
    assert!(shape.run().is_err());
    let mut q = request(&[0, 0]);
    q.lookback = 1;
    assert!(q.run().is_err());
    let mut q = request(&[0, 0]);
    q.allowance = 0.;
    assert!(q.run().is_err());
    let mut q = request(&[0, 0]);
    q.windows[1].tick = 0;
    assert!(q.run().is_err());
}

// Compare identical marginal distributions in permuted versus clustered order.
// Every 128-tick history has exactly 64 ticks on either side of the reference.
#[test]
fn order_experiment() {
    for threshold in [0.03, 0.06, 0.09] {
        let mut summary = [(0, 0, 0); 2];
        for seed in 1..=200 {
            let mut state = seed as u64;
            for (index, width) in [1, 8].into_iter().enumerate() {
                let mut blocks: Vec<_> = (0..128 / width)
                    .map(|i| if i % 2 == 0 { 60 } else { 40 })
                    .collect();
                for i in (1..blocks.len()).rev() {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let j = ((state as u128 * (i + 1) as u128) >> 64) as usize;
                    blocks.swap(i, j);
                }
                let mut samples = vec![50];
                for n in blocks {
                    samples.extend(std::iter::repeat_n(n, width));
                }
                let mut q = request(&samples);
                q.threshold = threshold;
                let r = q.run().unwrap();
                summary[index].0 += usize::from(!r.crossings.is_empty());
                summary[index].1 += r.crossings.len();
                summary[index].2 += r.above_threshold_ticks;
                assert_eq!(r.static_breach_ticks, 0);
            }
        }
        println!(
            "threshold={threshold} single={:?} blocks={:?}",
            summary[0], summary[1]
        );
        if threshold == 0.03 {
            assert!(summary[1].0 > summary[0].0);
        }
        if threshold == 0.09 {
            assert_eq!(summary, [(0, 0, 0); 2]);
        }
    }
}
