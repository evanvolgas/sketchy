use serde_json::{Value, json};
use sketchy::operations::invoke;

fn example() -> Value {
    serde_json::from_str(include_str!("../examples/attention.json")).unwrap()
}

fn run(arg: Value) -> Value {
    invoke("route_backtest", arg).unwrap()
}

#[test]
fn actual_routes_and_budget_ranking() {
    let input = example();
    let out = run(input.clone());
    assert_eq!(out["observation_mode"], "caller_managed");
    let mut scoped = input.clone();
    scoped["scope"] = json!("demo");
    assert!(invoke("route_backtest", scoped).is_err());
    assert_eq!(out["selected"], 1);
    assert_eq!(
        out["coverage"],
        json!({"clean_ticks":4,"owner_incidents":1,"page_incidents":1,"unlabeled_ticks":0})
    );
    for (i, c) in input["candidates"].as_array().unwrap().iter().enumerate() {
        let mut preview = c.clone();
        for k in ["owner", "dataset", "last_good_tick", "observations"] {
            preview[k] = input[k].clone();
        }
        let report = invoke("alert_preview", preview).unwrap();
        let score = &out["scores"][i];
        for (key, route) in [
            ("owner_notices", "owner"),
            ("pages", "page"),
            ("resolutions", "resolve"),
        ] {
            let count = report["events"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|e| e["route"] == route)
                .count();
            assert_eq!(score[key], count);
        }
        assert_eq!(score["cost"], [14, 10, 73, 11][i]);
    }
    let scores = &out["scores"];
    assert_eq!(scores[0]["over_budget"], json!(["owner_notices", "pages"]));
    assert_eq!(scores[0]["unmatched_pages"], 1);
    assert_eq!(scores[0]["clean_owner_notices"], 1);
    assert_eq!(scores[1]["delay_ticks"], 3);
    assert_eq!(scores[1]["worst_delay_ticks"], 2);
    assert_eq!(scores[2]["over_budget"], json!(["misses", "missed_pages"]));
    assert_eq!(scores[3]["over_budget"], json!(["delay_ticks"]));
}

#[test]
fn refuse_missing_labels_or_impossible_limits() {
    let mut args = example();
    args["budgets"]["max_pages"] = json!(0);
    let out = run(args);
    assert_eq!(
        out["selection_blockers"],
        json!(["no_candidate_within_budget"])
    );
    assert!(out["selected"].is_null());
    let mut args = example();
    args["labels"][0]["first"] = json!(2);
    let out = run(args);
    assert!(out["selected"].is_null());
    assert_eq!(out["selection_blockers"], json!(["unlabeled_ticks"]));
    assert_eq!(out["coverage"]["unlabeled_ticks"], 1);
    assert_eq!(out["scores"][0]["unlabeled_interruptions"], 1);
    assert_eq!(out["scores"][0]["clean_owner_notices"], 0);
    assert!(
        out["scores"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["cost"].is_null())
    );
    let mut args = example();
    args["labels"] = json!([]);
    let out = run(args);
    assert!(out["selected"].is_null());
    assert_eq!(out["coverage"]["unlabeled_ticks"], 10);
    assert_eq!(
        out["selection_blockers"],
        json!([
            "unlabeled_ticks",
            "no_clean_ticks",
            "no_owner_incidents",
            "no_page_incidents"
        ])
    );
}

#[test]
fn new_issue_cannot_get_credit_for_old_escalation() {
    let mut args = example();
    // Tick seven warns, tick eight pages. Only the latter is labeled critical.
    args["labels"][2]["last"] = json!(7);
    args["labels"][3]["first"] = json!(8);
    let score = &run(args)["scores"][1];
    assert_eq!(score["missed_pages"], 1);
    assert_eq!(score["matched_page"], 0);
    assert_eq!(score["unmatched_pages"], 1);
    assert_eq!(score["clean_owner_notices"], 1);
}

#[test]
fn repeated_interruptions_within_an_incident_are_charged_once_each() {
    let mut args = example();
    args["observations"][5]["impact_confirmed"] = json!(true);
    args["observations"][6] = json!({"tick":7,"verdict":"pass","published":true,"incident":false,"impact_confirmed":false,"reason":"apparent recovery"});
    args["observations"][7]["impact_confirmed"] = json!(true);
    let score = &run(args)["scores"][1];
    assert_eq!(score["pages"], 2);
    assert_eq!(score["matched_page"], 1);
    assert_eq!(score["unmatched_pages"], 1);
    assert_eq!(score["missed_pages"], 0);
    assert_eq!(score["delay_ticks"], 1);
    assert_eq!(score["cost"], 12);
}

#[test]
fn reject_bad_labels_thresholds_and_timelines() {
    for (field, replacement) in [
        ("/labels/0/first", json!(0)),
        ("/labels/0/last", json!(3)),
        ("/labels/4/last", json!(11)),
        ("/labels/2/needed", json!("ignored")),
        ("/costs/page", json!(0)),
        ("/costs/miss_owner", json!(u64::MAX)),
        ("/observations/3/tick", json!(u64::MAX)),
        ("/last_good_tick", json!(u64::MAX)),
        ("/observations/1/verdict", json!("reject")),
        ("/candidates/2/page_after_ticks", json!(3)),
        ("/candidates", json!([])),
        (
            "/candidates",
            json!(vec![example()["candidates"][0].clone(); 65]),
        ),
    ] {
        let mut args = example();
        *args.pointer_mut(field).unwrap() = replacement;
        assert!(invoke("route_backtest", args).is_err(), "{field}");
    }
}

fn forward() -> Value {
    let mut args = example();
    for (field, keys) in [
        ("observations", &["tick"][..]),
        ("labels", &["first", "last"][..]),
    ] {
        let list = args[field].as_array_mut().unwrap();
        for mut item in list.clone() {
            for key in keys {
                item[key] = json!(item[key].as_u64().unwrap() + 10);
            }
            list.push(item);
        }
    }
    args["holdout"] = json!({"first_tick":11,"budgets":args["budgets"]});
    args
}

#[test]
fn forward_test_can_veto_but_cannot_replace_the_training_winner() {
    let mut args = forward();
    let original = run(example());
    let ok = run(args.clone());
    assert_eq!(ok["scores"], original["scores"]);
    assert_eq!(ok["selected"], 1);
    assert_eq!(ok["holdout"]["score"], original["scores"][1]);
    // A shorter second incident needs paging sooner than the winner can manage.
    args["observations"][17] = args["observations"][19].clone();
    args["observations"][17]["tick"] = json!(18);
    let failed = run(args);
    assert_eq!(failed["scores"], original["scores"]);
    assert_eq!(failed["holdout"]["training_winner"], 1);
    assert_eq!(failed["holdout"]["score"]["missed_pages"], 1);
    assert!(failed["selected"].is_null());
    assert_eq!(failed["selection_blockers"], json!(["holdout_failed"]));
}

#[test]
fn validation_keeps_pages_open_and_refuses_incomplete_coverage() {
    let mut args = forward();
    // Still paged at tick 11. Confirming the same issue must not send a second page.
    args["observations"][9] = json!({"tick":10,"published":false,"reason":"waiting"});
    args["observations"][10]["impact_confirmed"] = json!(true);
    let ok = run(args.clone());
    assert_eq!(ok["holdout"]["score"]["pages"], 1);
    assert_eq!(ok["holdout"]["score"]["resolutions"], 3);
    assert_eq!(ok["selected"], 1);
    args["labels"][5]["first"] = json!(12);
    let partial = run(args.clone());
    assert!(partial["selected"].is_null());
    assert_eq!(partial["holdout"]["blockers"], json!(["unlabeled_ticks"]));
    assert!(partial["holdout"]["score"]["cost"].is_null());
    args["budgets"]["max_pages"] = json!(0);
    assert!(run(args.clone())["holdout"]["score"].is_null());
    args["observations"][19]["reason"] = json!("");
    assert!(invoke("route_backtest", args).is_err());
}

#[test]
fn holdout_requires_a_later_distinct_period() {
    for start in [1, 4, 9, 21] {
        let mut args = forward();
        args["holdout"]["first_tick"] = json!(start);
        assert!(invoke("route_backtest", args).is_err());
    }
    let mut args = example();
    args["labels"][4] = json!({"first":11,"last":11,"needed":"clean"});
    assert!(invoke("route_backtest", args).is_err());
}
