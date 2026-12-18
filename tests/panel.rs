use serde_json::{Value, json};
use sketchy::operations::invoke;
fn request(n: usize) -> Value {
    let history = (0..n)
        .map(|tick| json!({"tick":tick,"scores":{"spike":tick%9,"trend":0}}))
        .collect::<Vec<_>>();
    json!({"history":history,"current":{"tick":n,"scores":{"spike":0,"trend":1}}})
}
fn run(x: Value) -> Value {
    invoke("drift_panel", x).unwrap()
}
#[test]
fn one_global_test_rejects_spikes_and_respects_ties() {
    let mut args = request(99);
    let out = run(args.clone());
    assert_eq!(out["status"], "review");
    assert_eq!(out["p_value"], 0.01);
    assert_eq!(out["drivers"][0]["name"], "trend");
    args["current"]["scores"]["trend"] = json!(-0.0);
    let out = run(args);
    assert_eq!(out["status"], "quiet");
    assert_eq!(out["p_value"], 1.);
    assert_eq!(out["drivers"][1]["tail_rank"], 100);
}
#[test]
fn calibrated_on_matching_context_only_and_abstains_on_holes() {
    let mut args = request(40);
    args["current"]["context"] = json!("sale");
    assert!(invoke("drift_panel", args.clone()).is_err());
    for t in 0..40 {
        args["history"][t]["context"] = json!(if t % 2 == 0 { "regular" } else { "sale" });
        if t % 2 == 0 {
            args["history"][t]["scores"]["trend"] = Value::Null;
        }
    }
    let a = run(args.clone());
    assert_eq!(a["matched_ticks"], 20);
    assert_eq!(a["status"], "review");
    args["history"][1]["scores"]["trend"] = Value::Null;
    let a = run(args.clone());
    assert_eq!(a["status"], "abstain");
    assert_eq!(a["unsupported"], json!(["trend"]));
    args["current"]["context"] = json!("never-seen");
    assert_eq!(run(args)["reason"], "insufficient_calibration");
    let mut x = request(99);
    x["alpha"] = json!(0.005);
    let a = run(x);
    assert_eq!(a["status"], "abstain");
    assert!(a["p_value"].is_null());
    let mut x = request(99);
    x["current"]["scores"]["spike"] = Value::Null;
    assert_eq!(run(x)["reason"], "unsupported_scores");
}
#[test]
fn global_rank_includes_both_opportunities_to_trigger() {
    // Make each row the test point once. A level of 5% admits at most
    // two of the forty positions, including discrete ties and repeated columns.
    let n = 40;
    let mut seen = vec![];
    for last in 0..n {
        let mut rows=(0..n).map(|i|{
       let j=(i+last+1)%n;
       json!({"tick":i,"scores":{"a":(j*13)%43,"b":(j*13)%43,"c":(j*17)%41,"d":j%3,"e":j/7}})
   }).collect::<Vec<_>>();
        let test = rows.pop().unwrap();
        let result = run(json!({"history":rows,"current":test}));
        assert_eq!(result["advisory_only"], true);
        seen.push(result["p_value"].as_f64().unwrap());
    }
    seen.sort_by(f64::total_cmp);
    for (i, &p) in seen.iter().enumerate() {
        assert!(p >= (i + 1) as f64 / n as f64);
    }
}
#[test]
fn changed_score_definitions_and_lookahead_fail() {
    let mut x = request(63);
    x["current"]["scores"]["extra"] = json!(1.);
    assert!(invoke("drift_panel", x).is_err());
    let mut x = request(63);
    x["current"]["tick"] = json!(62);
    assert!(invoke("drift_panel", x).is_err());
}

#[test]
fn a_single_extreme_spike_can_reach_the_rank_floor() {
    // The last clean row wins on the aggregate. Both tests get a chance
    // to nominate the most unusual row, even at the smallest possible level.
    let history = (0..99)
        .map(|i| json!({"tick":i,"scores":{"a":i,"b":i,"c":i,"d":i}}))
        .collect::<Vec<_>>();
    let out = run(json!({"alpha":0.01,"history":history,
        "current":{"tick":99,"scores":{"a":1e6,"b":0,"c":0,"d":0}}}));
    assert_eq!(out["status"], "review");
    assert_eq!(out["min_p_value"], 0.01);
    assert_eq!(out["aggregate_rank"], 32);
    assert_eq!(out["peak_rank"], 1);
}

#[test]
fn indistinguishable_windows_cannot_be_sorted_by_recency() {
    let mut args = request(19);
    for row in args["history"].as_array_mut().unwrap() {
        row["scores"] = json!({"spike":0,"trend":1});
    }
    let out = run(args);
    assert_eq!(out["p_value"], 1.);
    assert_eq!(out["min_p_value"], 1.);
    assert_eq!(out["rank_resolution"], 0.05);
    assert_eq!(out["limited_by_ties"], true);
}
