use serde_json::{Value, json};
use sketchy::{demo::learning_request, operations::invoke};

fn steady() -> Value {
    json!({
        "series":"orders", "layout":{"column":"price","cuts":[5]},
        "signals":["nulls"],"history":vec![json!({"bins":[700,300],"nulls":0,"invalid":0}); 140]
    })
}

fn learn(request: Value) -> Value {
    invoke("learn", request).unwrap()
}

fn spike(request: &mut Value, tick: usize, n: u64) {
    request["history"][tick] = json!({"bins":[700-n,300],"nulls":n,"invalid":0});
}

#[test]
fn learns_without_supplied_policies_and_resumes_after_holdout() {
    let mut request = learning_request();
    let fit = learn(request.clone());
    assert_eq!(fit["period"], 7);
    assert_eq!(fit["training_ticks"], 70);
    assert_eq!(fit["tuning"]["matched"], 1);
    assert_eq!(fit["holdout"]["matched"], 1);
    assert_eq!(fit["holdout"]["unmatched_opens"], 0);
    assert_eq!(fit["history_reviewed"], true);
    assert_eq!(fit["shadow_only"], true);
    assert_eq!(fit["status"], "shadow");
    assert_eq!(fit, learn(request.clone()));
    request["history"]
        .as_array_mut()
        .unwrap()
        .push(json!({"bins":[700,300],"nulls":200,"invalid":0}));
    let windows = request["history"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(tick, w)| {
            let mut w = w.clone();
            w["series"] = request["series"].clone();
            w["layout"] = request["layout"].clone();
            w["tick"] = json!(tick);
            w["complete"] = json!(true);
            w
        })
        .collect::<Vec<_>>();
    let replay = invoke("replay", json!({"policy":fit["policy"],"windows":windows})).unwrap();
    let shadow = invoke(
        "shadow",
        json!({"policy":fit["policy"],"reference":fit["reference"],"windows":[windows[140]]}),
    )
    .unwrap();
    assert_eq!(shadow["decisions"][0], replay["decisions"][140]);
    assert_eq!(shadow["openings"], 1);
    assert_eq!(shadow["next_reference"]["through_tick"], 140);
    assert_eq!(shadow["next_reference"]["slots"], fit["reference"]["slots"]);
}

#[test]
fn later_data_may_veto_the_winner_but_cannot_choose_one() {
    let mut a = steady();
    a["max_false_opens"] = json!(0);
    let clean = learn(a.clone());
    assert_eq!(clean["status"], "shadow");
    assert_eq!(clean["history_reviewed"], false);
    spike(&mut a, 110, 300);
    let rejected = learn(a.clone());
    for key in ["noise", "season_discovery", "tuning", "candidates"] {
        assert_eq!(clean[key], rejected[key]);
    }
    assert_eq!(rejected["holdout"]["unmatched_opens"], 1);
    assert_eq!(rejected["status"], "abstain");
    assert!(rejected["policy"].is_null() && rejected["reference"].is_null());
    a["incidents"] = json!([{"first":110,"last":110,"signal":"nulls"}]);
    let reviewed = learn(a);
    assert_eq!(clean["policy"], reviewed["policy"]);
    assert_eq!(reviewed["holdout"]["matched"], 1);
}

#[test]
fn budget_and_detector_state_continue_across_split_boundaries() {
    let mut a = steady();
    a["max_false_opens"] = json!(1);
    spike(&mut a, 101, 200);
    spike(&mut a, 108, 200);
    let report = learn(a);
    assert_eq!(report["tuning"]["unmatched_opens"], 1);
    assert_eq!(report["holdout"]["unmatched_opens"], 1);
    assert_eq!(report["holdout"]["peak_unmatched_opens"], 2);
    assert_eq!(report["status"], "abstain");
    let mut a = steady();
    spike(&mut a, 139, 200);
    let fit = learn(a);
    let w = json!({"series":"orders","layout":fit["policy"]["layout"],"tick":140,"complete":true,"bins":[500,300],"nulls":200,"invalid":0});
    let result = invoke(
        "shadow",
        json!({"policy":fit["policy"],"reference":fit["reference"],"windows":[w]}),
    )
    .unwrap();
    assert_eq!(result["incident"], true);
    assert_eq!(result["openings"], 0);
}

#[test]
fn missed_labels_and_insufficient_support_cannot_earn_hits() {
    let mut a = steady();
    a["incidents"] = json!([{"first":121,"last":121,"signal":"nulls"}]);
    let missed = learn(a.clone());
    assert_eq!(missed["status"], "abstain");
    assert_eq!(missed["holdout"]["missed"], 1);
    a["signals"] = json!(["shape", "nulls"]);
    a["history"][121] = json!({"bins":[0,0],"nulls":1000,"invalid":0});
    let caught = learn(a.clone());
    assert_eq!(caught["holdout"]["matched"], 1);
    assert_eq!(caught["holdout"]["unsupported_ticks"], 1);
    a["incidents"][0]["signal"] = json!("shape");
    assert_eq!(learn(a)["holdout"]["missed"], 1);
}

#[test]
fn no_seasonal_leakage_at_fractional_cycles() {
    let mut a = steady();
    a["period"] = json!(7);
    a["history"].as_array_mut().unwrap().truncate(100);
    a["history"][50]["nulls"] = json!(200);
    a["incidents"] = json!([{"first":50,"last":50}]);
    let result = learn(a);
    assert_eq!(result["training_ticks"], 49);
    assert_eq!(result["tuning"]["matched"], 1);
    assert!(
        result["reference"]["slots"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["nulls"] == 0)
    );
}

#[test]
fn rejects_ambiguous_history_instead_of_silently_changing_scope() {
    for (key, value) in [
        ("signals", json!(["shape", "shape"])),
        ("period", json!(12)),
        ("budget_ticks", json!(0)),
        ("incidents", json!([{"first":40,"last":43}])),
        ("incidents", json!([{"first":104,"last":105}])),
        (
            "incidents",
            json!([{"first":80,"last":80,"signal":"volume"}]),
        ),
        ("history", json!([])),
        ("max_false_open", json!(1)),
    ] {
        let mut a = steady();
        a[key] = value;
        assert!(invoke("learn", a).is_err(), "{key}");
    }
    for (key, value) in [
        ("complete", json!(false)),
        ("tick", json!(500)),
        ("bins", json!([1])),
        ("bins", json!([u64::MAX, 1])),
    ] {
        let mut a = steady();
        a["history"][2][key] = value;
        assert!(invoke("learn", a).is_err());
    }
}

#[test]
fn later_feedback_scores_real_openings_without_changing_detection() {
    let fit = learn(steady());
    let windows=(140..175).map(|tick| {
        let count=if tick == 142 || tick == 154 { 250 } else { 0 };
        json!({"series":"orders","layout":fit["policy"]["layout"],"tick":tick,"complete":tick!=163,
            "bins":[700-count,300],"nulls":count,"invalid":0})
    }).collect::<Vec<_>>();
    let mut args = json!({"policy":fit["policy"],"reference":fit["reference"],"windows":windows});
    let original = invoke("shadow", args.clone()).unwrap();
    assert!(original.get("review").is_none());
    args["feedback"] = json!({"incidents":[{"first":142,"last":142,"signal":"nulls"},
        {"first":163,"last":163,"signal":"nulls"}],"max_false_opens":0});
    let reviewed = invoke("shadow", args.clone()).unwrap();
    assert_eq!(original["decisions"], reviewed["decisions"]);
    assert_eq!(original["next_reference"], reviewed["next_reference"]);
    let score = &reviewed["review"];
    assert_eq!(score["matched"], 1);
    assert_eq!(score["missed"], 1);
    assert_eq!(score["unmatched_opens"], 1);
    assert_eq!(score["unsupported_ticks"], 1);
    assert_eq!(
        score["blockers"],
        json!(["interruption_budget_exceeded", "miss_budget_exceeded"])
    );
    args["feedback"]["incidents"][0]["first"] = json!(139);
    assert!(invoke("shadow", args).is_err());
}

#[test]
fn a_single_row_cannot_cross_a_two_row_threshold() {
    let n = (1_u64 << 53) / 6;
    let mut req = steady();
    req["history"] = json!(vec![json!({"bins":[n/2,n-n/2],"nulls":0,"invalid":0}); 48]);
    req["period"] = json!(4);
    let fit = learn(req);
    let w = |tick, nulls: u64| {
        json!({"tick":tick,"complete":true,"layout":fit["policy"]["layout"],
        "series":"orders","bins":[n/2-nulls,n-n/2],"nulls":nulls,"invalid":0})
    };
    let result = invoke(
        "shadow",
        json!({"policy":fit["policy"],"reference":fit["reference"],
        "windows":[w(48,1),w(49,2)]}),
    )
    .unwrap();
    assert_eq!(result["decisions"][0]["incident"], false);
    assert_eq!(result["decisions"][1]["transition"], "opened");
}

#[test]
fn quiet_requires_evidence_and_every_seasonal_phase() {
    let mut req = steady();
    req["period"] = json!(7);
    req["signals"] = json!(["shape", "nulls"]);
    for tick in (105..140).step_by(7) {
        req["history"][tick] = json!({"bins":[0,0],"nulls":1000,"invalid":0});
    }
    let fit = learn(req);
    assert_eq!(fit["status"], "abstain");
    assert_eq!(fit["holdout"]["supported_background_phases"], 6);
    assert_eq!(fit["holdout"]["supported_background_ticks"], 30);
    assert_eq!(fit["holdout"]["longest_supported_run"], 6);
    assert_eq!(fit["holdout"]["full_budget_span"], false);
    assert!(
        fit["evidence_limits"]
            .as_array()
            .unwrap()
            .contains(&json!("no_full_supported_budget_span"))
    );
    assert!(
        fit["blockers"]
            .as_array()
            .unwrap()
            .contains(&json!("insufficient_seasonal_background"))
    );

    let fit = learn(steady());
    let windows = (140..170)
        .map(|tick| {
            json!({
                "tick":tick, "complete":false,"series":"orders","layout":fit["policy"]["layout"],
                "bins":[0,0],"nulls":0,"invalid":0
            })
        })
        .collect::<Vec<_>>();
    let out = invoke("shadow", json!({"policy":fit["policy"],"reference":fit["reference"],"windows":windows,"feedback":{"incidents":[]}})).unwrap();
    assert_eq!(out["review"]["unsupported_ticks"], 30);
    assert_eq!(out["review"]["full_budget_span"], false);
    assert_eq!(
        out["review"]["blockers"],
        json!(["insufficient_signal_coverage"])
    );
}

#[test]
fn a_weekly_challenge_cannot_sample_only_one_day() {
    let mut req = steady();
    req["history"] = json!(vec![req["history"][0].clone(); 336]);
    req["period"] = json!(7);
    let clean = learn(req.clone());
    for scenario in clean["holdout"]["synthetic"].as_array().unwrap() {
        assert_eq!(scenario["tested_phases"], 7);
        assert_eq!(
            scenario["tested"],
            if scenario["change"] == 0.25 { 84 } else { 14 }
        );
    }
    // Five days expect elevated nulls. Simulated +25 pp faults would
    // disappear into that baseline. Testing only day 0 hid the misses.
    for i in 0..168 {
        if !matches!(i % 7, 0 | 3) {
            spike(&mut req, i, 650);
        }
    }
    let result = learn(req);
    assert_eq!(result["status"], "abstain");
    assert_eq!(
        result["tuning"]["synthetic"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["missed"],
        60
    );
}

#[test]
fn learned_policies_are_invariant_to_signal_order_and_signed_zero() {
    let mut req = steady();
    req["signals"] = json!(["volume", "shape", "nulls"]);
    req["layout"]["cuts"] = json!([-0.0]);
    let a = learn(req.clone());
    assert_eq!(a["status"], "shadow");
    assert!(
        a["policy"]["layout"]["cuts"][0]
            .as_f64()
            .unwrap()
            .is_sign_positive()
    );
    req["signals"] = json!(["nulls", "shape", "volume"]);
    req["layout"]["cuts"] = json!([0.0]);
    assert_eq!(a, learn(req));
}

#[test]
fn heavy_and_light_seasons_use_frozen_limits_in_both_replay_and_shadow() {
    let mut req = steady();
    req["signals"] = json!(["shape"]);
    req["period"] = json!(3);
    for i in 0..140 {
        req["history"][i] = json!({"bins":if i%3==0 {[3500,1500]}else{[35000,15000]},"nulls":0,"invalid":0,"tick":i+5});
    }
    let fit = learn(req.clone());
    assert_eq!(fit["status"], "shadow");
    let scale = &fit["policy"]["rules"][0]["phase_scale"];
    assert_eq!(scale[0], 1.);
    assert_eq!(scale[1], 1.);
    assert_eq!(scale[2], 10_f64.sqrt());
    let mut windows = req["history"].as_array().unwrap().clone();
    for tick in 145..151 {
        windows.push(json!({"tick":tick,"bins":[352,148],"nulls":0,"invalid":0}));
    }
    for w in &mut windows {
        w["series"] = req["series"].clone();
        w["layout"] = req["layout"].clone();
        w["complete"] = json!(true);
    }
    let replay = invoke("replay", json!({"policy":fit["policy"],"windows":windows})).unwrap();
    let result = invoke(
        "shadow",
        json!({"policy":fit["policy"],"reference":fit["reference"],"windows":&windows[140..]}),
    )
    .unwrap();
    assert_eq!(
        result["decisions"].as_array().unwrap(),
        &replay["decisions"].as_array().unwrap()[140..]
    );
    for decision in result["decisions"].as_array().unwrap() {
        let slot = decision["slot"].as_u64().unwrap() as usize;
        let nominal = fit["policy"]["rules"][0]["threshold"].as_f64().unwrap();
        assert_eq!(
            decision["signals"][0]["threshold"],
            nominal * scale[slot].as_f64().unwrap()
        );
    }
    // A valid nominal rate can become impossible after seasonal scaling.
    let mut outside = fit["policy"].clone();
    outside["rules"][0]["threshold"] = json!(0.5);
    outside["rules"][0]["urgent_threshold"] = Value::Null;
    assert!(invoke("replay", json!({"policy":outside,"windows":windows})).is_err());
    for bad in [json!([1., 1.]), json!([0., 1., 1.]), json!([1., 5., 1.])] {
        let mut policy = fit["policy"].clone();
        policy["rules"][0]["phase_scale"] = bad;
        assert!(invoke("replay", json!({"policy":policy,"windows":windows})).is_err());
    }
}

#[test]
fn test_every_large_fault_start_including_real_recovery() {
    let mut req = steady();
    req["history"] = json!(vec![req["history"][0].clone(); 448]);
    let mut labels = vec![];
    for i in [349, 377, 405, 433] {
        spike(&mut req, i, 200);
        spike(&mut req, i + 1, 200);
        labels.push(json!({"first":i,"last":i+1,"signal":"nulls"}));
    }
    req["incidents"] = json!(labels);
    let fit = learn(req);
    assert_eq!(fit["status"], "shadow");
    let last = fit["holdout"]["synthetic"]
        .as_array()
        .unwrap()
        .last()
        .unwrap();
    assert_eq!(last["tested"], 104);
    assert_eq!(last["missed"], 8);
}

#[test]
fn isolated_unmarked_changes_are_hints_only() {
    let mut req = steady();
    for tick in 79..=85 {
        spike(&mut req, tick, 4);
    }
    let fit = learn(req.clone());
    assert_eq!(fit["status"], "shadow");
    assert_eq!(fit["tuning"]["unmatched_opens"], 0);
    assert_eq!(fit["review_hint"]["first"], 79);
    assert_eq!(fit["review_hint"]["last"], 85);
    assert_eq!(fit["review_hint"]["ratio"], 4.);
    assert_eq!(fit["review_hint"]["signal"], "nulls");
    // The review must not use the holdout to locate an example.
    spike(&mut req, 118, 250);
    assert_eq!(learn(req.clone())["review_hint"], fit["review_hint"]);
    req["incidents"] = json!([{"first":79,"last":85,"signal":"nulls"}]);
    let reviewed = learn(req);
    assert!(reviewed.get("review_hint").is_none());
    assert_eq!(reviewed["tuning"]["matched"], 1);

    let mut boundary = steady();
    spike(&mut boundary, 104, 4);
    assert!(learn(boundary).get("review_hint").is_none());
}

#[test]
fn feedback_distinguishes_a_new_signal_from_a_fresh_incident() {
    let mut req = steady();
    req["signals"] = json!(["volume", "nulls"]);
    let fit = learn(req);
    let windows = (140..146).map(|tick| {
        let missing = if tick==142 {250} else {0};
        let second=if tick==140 {2000} else {300};
        json!({"series":"orders","layout":fit["policy"]["layout"],"tick":tick,"complete":tick!=144,
            "bins":[700-missing,second],"nulls":missing,"invalid":0})
    }).collect::<Vec<_>>();
    let labels = json!([{"first":140,"last":140,"signal":"volume"},
        {"first":142,"last":142,"signal":"nulls"},{"first":144,"last":144,"signal":"nulls"}]);
    let result = invoke(
        "shadow",
        json!({"policy":fit["policy"],"reference":fit["reference"],"windows":windows,
        "feedback":{"incidents":labels}}),
    )
    .unwrap();
    let review = &result["review"];
    assert_eq!(review["matched"], 1);
    assert_eq!(review["missed"], 2);
    assert_eq!(review["outcomes"][0]["detected_at"], 140);
    let missed = &review["outcomes"][1];
    assert_eq!(missed["first_breach"], 142);
    assert_eq!(missed["first_rule_opening"], 142);
    assert!(missed["first_series_opening"].is_null());
    assert!(missed["detected_at"].is_null());
    assert_eq!(review["outcomes"][2]["supported_ticks"], 0);
    let arm = json!({"policy":fit["policy"],"reference":fit["reference"]});
    let trial = invoke(
        "shadow_trial",
        json!({
            "current":arm,"candidate":arm,"windows":windows,"feedback":{"incidents":labels}
        }),
    )
    .unwrap();
    for side in ["current", "candidate"] {
        assert_eq!(trial[side], *review);
        let summary = &trial["review_diagnostics"][side];
        assert_eq!(
            summary["misses"],
            json!({
                "no_support":[144], "no_breach":[], "breach_without_rule_opening":[],
                "rule_opened_during_incident":[142]
            })
        );
        assert_eq!(summary["active_over_ten_percent"], true);
    }
}

#[test]
fn a_cheaper_candidate_does_not_hide_new_misses() {
    let current = learn(steady());
    let mut req = steady();
    for tick in 0..140 {
        spike(&mut req, tick, 10);
    }
    let candidate = learn(req);
    let arm = |fit: &Value| json!({"policy":fit["policy"],"reference":fit["reference"]});
    let windows = (140..170)
        .map(|tick| {
            json!({"series":"orders","layout":current["policy"]["layout"],"tick":tick,
        "complete":true,"bins":[690,300],"nulls":10,"invalid":0})
        })
        .collect::<Vec<_>>();
    let mut args = json!({"current":arm(&current),"candidate":arm(&candidate),"windows":windows,
        "feedback":{"incidents":[{"first":140,"last":140,"signal":"nulls"}],"costs":{"miss":5.,"false_open":1.,"late_tick":0.25,"false_active_tick":1.}}});
    let result = invoke("shadow_trial", args.clone()).unwrap();
    assert_eq!(result["current"]["matched"], 1);
    assert_eq!(result["candidate"]["missed"], 1);
    assert_eq!(result["cost_change"], -24.);
    assert_eq!(result["clean_time"]["quiet_change"], 29);
    assert_eq!(result["clean_time"]["current"]["overlap"], 29);
    assert_eq!(result["clean_time"]["joint_supported"], 29);
    assert_eq!(
        result["evidence_limits"],
        json!(["too_few_supported_clean_ticks"])
    );
    assert_eq!(result["incident_changes"]["newly_missed"], json!([140]));
    let diagnostics = &result["review_diagnostics"];
    assert_eq!(
        diagnostics["candidate"]["misses"]["no_breach"],
        json!([140])
    );
    assert_eq!(diagnostics["candidate"]["active_over_ten_percent"], false);
    assert_eq!(diagnostics["current"]["active_over_ten_percent"], true);
    assert_eq!(
        result["candidate"]["blockers"],
        json!(["miss_budget_exceeded"])
    );
    assert_eq!(result["next_references"]["candidate"]["through_tick"], 169);
    assert_eq!(result["shadow_only"], true);
    args["feedback"]["incidents"] = json!([]);
    args["windows"].as_array_mut().unwrap().truncate(5);
    assert_eq!(
        invoke("shadow_trial", args.clone()).unwrap()["evidence_limits"],
        json!([
            "no_reviewed_failures",
            "no_full_supported_budget_span",
            "too_few_supported_clean_ticks"
        ])
    );
    let feedback = args.as_object_mut().unwrap().remove("feedback").unwrap();
    assert!(invoke("shadow_trial", args.clone()).is_err());
    args["feedback"] = feedback;
    args["candidate"]["reference"] = result["next_references"]["candidate"].clone();
    assert!(invoke("shadow_trial", args.clone()).is_err());
    let mut req = steady();
    req["signals"] = json!(["volume"]);
    args["candidate"] = arm(&learn(req));
    assert!(invoke("shadow_trial", args).is_err());
}

#[test]
fn compare_only_ticks_both_policies_could_score() {
    let mut req = steady();
    req["period"] = json!(7);
    let a = learn(req.clone());
    req["min_rows"] = json!(400);
    let b = learn(req);
    let arm = |f: &Value| json!({"policy":f["policy"],"reference":f["reference"]});
    let windows=(140..210).map(|tick| {
        let bins=if tick%7==3 {[140,60]} else {[700,300]};
        json!({"series":"orders","tick":tick,"bins":bins,"nulls":0,"invalid":0,"complete":true,"layout":a["policy"]["layout"]})
    }).collect::<Vec<_>>();
    let result=invoke("shadow_trial",json!({"current":arm(&a),"candidate":arm(&b),"windows":windows,"feedback":{"incidents":[]}})).unwrap();
    assert_eq!(result["current"]["unsupported_ticks"], 0);
    assert_eq!(result["candidate"]["unsupported_ticks"], 10);
    assert_eq!(result["clean_time"]["owner_clean"], 70);
    assert_eq!(result["clean_time"]["joint_supported"], 60);
    assert_eq!(result["clean_time"]["quiet_change"], 0);
    assert!(
        result["evidence_limits"]
            .as_array()
            .unwrap()
            .contains(&json!("incomplete_clean_cycle"))
    );
}

#[test]
fn paired_faults_expose_misses_hidden_by_alternating_directions() {
    for (signal, layout) in [
        ("shape", json!({"column":"v","cuts":[1]})),
        ("shape", json!({"column":"v","levels":["ok"]})),
        ("volume", json!({"column":"v","cuts":[1]})),
    ] {
        for flip in [false, true] {
            let history = (0..140)
                .map(|i| {
                    let high = (i % 2 == 0) ^ flip;
                    let bins = if i < 70 {
                        [500, 500]
                    } else if signal == "volume" {
                        if high { [700, 700] } else { [300, 300] }
                    } else if high {
                        [660, 340]
                    } else {
                        [340, 660]
                    };
                    json!({"bins":bins,"nulls":0,"invalid":0})
                })
                .collect::<Vec<_>>();
            let fit =
                learn(json!({"series":"x","signals":[signal],"layout":layout,"history":history}));
            assert_eq!(fit["status"], "abstain");
            let severe = fit["tuning"]["synthetic"]
                .as_array()
                .unwrap()
                .last()
                .unwrap();
            assert_eq!(severe["tested"], 70);
            assert!(severe["missed"].as_u64().unwrap() >= 35);
        }
    }
}
