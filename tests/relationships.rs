use serde_json::{Value, json};
use sketchy::operations::invoke;
fn discover(history: Vec<Value>, current: Vec<Value>) -> Value {
    invoke(
        "relationships",
        json!({"history":history,"current":current}),
    )
    .unwrap()
}
fn check<'a>(r: &'a Value, kind: &str, columns: &[&str]) -> &'a Value {
    r["suggestions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["kind"] == kind && s["columns"] == json!(columns))
        .unwrap()
}

#[test]
fn swaps_with_unchanged_marginals_and_never_seen_keys() {
    let history = (0..80)
        .map(|i| {
            if i % 2 == 0 {
                json!({"country":"a-private","currency":"USD"})
            } else {
                json!({"country":"b-private","currency":"GBP"})
            }
        })
        .collect::<Vec<_>>();
    let mut future = history[..2].to_vec();
    future[0]["currency"] = json!("GBP");
    future[1]["currency"] = json!("USD");
    future.push(json!({"country":"other","currency":"USD"}));
    let result = discover(history.clone(), future);
    assert_eq!(result["status"], "review");
    assert_eq!(result["advisory_only"], true);
    let mapping = check(&result, "mapping", &["country", "currency"]);
    assert_eq!(mapping["first_violations"], json!([0, 1]));
    assert_eq!(mapping["unsupported"], 1);
    assert!(!result.to_string().contains("a-private"));
    let unknown = discover(history, vec![json!({"country":"new","currency":"new"})]);
    assert_eq!(unknown["status"], "inconclusive");
    assert_eq!(unknown["incomplete"], 2);
}

#[test]
fn the_second_slice_can_only_remove_rules() {
    let mut history=(0..80).map(|i|json!({"id":format!("id-{i}"), "buyer":format!("b-{}",i%2),"item":format!("p-{}",i%2)})).collect::<Vec<_>>();
    let current = history[..2].to_vec();
    let result = discover(history.clone(), current.clone());
    assert_eq!(result["validated"], 2); // A unique ID is never proof of a mapping.
    assert_eq!(result["status"], "no_exceptions");
    history[50]["buyer"] = json!("b-1");
    let veto = discover(history, current);
    assert_eq!(veto["proposed"], result["proposed"]);
    assert_eq!(veto["validated"], 0);
    assert_eq!(veto["status"], "inconclusive");
}

#[test]
fn arithmetic_is_exact_and_missing_rows_get_no_credit() {
    let history = (1..=76)
        .map(|i| json!({"price":3+i%4,"qty":i,"amount":(3+i%4)*i,"plus":3+i%4+i,"next":i+1}))
        .collect::<Vec<_>>();
    let mut future = history[..9].to_vec();
    future[0]["qty"] = json!(i64::MIN);
    future[0]["price"] = json!(-1);
    future[0]["amount"] = json!(i64::MIN);
    future[1]["next"] = json!(0);
    future[1]["amount"] = Value::Null;
    for w in &mut future {
        w["plus"] = json!(0);
    }
    let result = discover(history, future);
    let product = check(&result, "product", &["price", "qty", "amount"]);
    assert_eq!(product["violations"], 1);
    assert_eq!(product["unsupported"], 1);
    assert_eq!(
        check(&result, "sum", &["price", "qty", "plus"])["first_violations"],
        json!([0, 1, 2, 3, 4])
    );
    assert_eq!(
        check(&result, "less_or_equal", &["qty", "next"])["first_violations"],
        json!([1])
    );
}

#[test]
fn paired_missingness_requires_both_present_and_missing_examples() {
    let history=(0..64).map(|i|json!({"contact":(i%3>0).then_some("given"),"extension":(i%3>0).then_some(i),"x":null})).collect::<Vec<_>>();
    let r = discover(
        history.clone(),
        vec![json!({"contact":"given","extension":null,"x":null})],
    );
    assert_eq!(r["validated"], 1);
    assert_eq!(
        check(&r, "same_nulls", &["contact", "extension"])["violations"],
        1
    );
    for bad in [
        json!({"extension":null,"x":null}),
        json!({"contact":"given","extension":"four","x":null}),
        json!({"contact":"given","extension":9.5,"x":null}),
    ] {
        assert!(invoke("relationships", json!({"history":history,"current":[bad]})).is_err());
    }
}

#[test]
fn incidental_order_due_to_different_units_is_not_a_rule() {
    let history = (0..128)
        .map(|i| json!({"small":i%64,"large":60+i%64}))
        .collect();
    let report = discover(history, vec![json!({"small":63,"large":60})]);
    assert_eq!(report["validated"], 0);
    assert_eq!(report["status"], "inconclusive");
}

#[test]
fn subtotal_discovery_preserves_unknown_inputs_and_counts_each_row_once() {
    let history = (0..80)
        .map(|i| {
            let a = i % 7;
            let b = i % 11;
            let c = i % 5;
            let d = i % 3;
            json!({"a":a,"b":b,"c":c,"d":d,"subtotal":a+b+c,"total":a+b+c+d})
        })
        .collect::<Vec<_>>();
    let mut draft = history[..12].to_vec();
    draft[3]["b"] = json!(0);
    draft[5]["c"] = Value::Null;
    let result = discover(history, draft);
    assert_eq!(result["affected_rows"], 1);
    for cols in [
        &["a", "b", "c", "subtotal"][..],
        &["a", "b", "c", "d", "total"][..],
    ] {
        let sum = check(&result, "sum", cols);
        assert_eq!(sum["first_violations"], json!([3]));
        assert_eq!(sum["unsupported"], 1);
    }
}

#[test]
fn cancelling_inputs_cannot_pad_a_relationship() {
    let history = (0..80)
        .map(|i| json!({"a":i,"b":i*i,"c":-i*i,"d":i}))
        .collect::<Vec<_>>();
    let r = discover(history.clone(), history[..1].to_vec());
    assert!(
        !r["suggestions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["kind"] == "sum")
    );
}

#[test]
fn duplicated_columns_do_not_multiply_affected_rows_or_flood_the_first_page() {
    let history = (1..=64)
        .map(|i| {
            json!({"a":i,"b":i,"c":i,"d":i,"e":i,
        "f":i,"g":i,"h":i,"t":2*i})
        })
        .collect::<Vec<_>>();
    let mut current = history[0].clone();
    current["t"] = json!(3);
    let mut args = json!({"history":history,"current":[current]});
    let first = invoke("relationships", args.clone()).unwrap();
    assert_eq!(first["status"], "review");
    assert_eq!(first["affected_rows"], 1);
    assert_eq!(first["suggestions"].as_array().unwrap().len(), 12);
    assert_eq!(first["suggestions"][0]["violations"], 1);
    assert_eq!(first["next_offset"], 12);
    args["offset"] = first["next_offset"].clone();
    args["limit"] = json!(128);
    let next = invoke("relationships", args).unwrap();
    assert_eq!(next["affected_rows"], 1);
    assert_eq!(next["remaining"], 0);
    assert_ne!(first["suggestions"][0], next["suggestions"][0]);
}

#[test]
fn one_active_tender_per_order_cannot_teach_a_sum() {
    let mut history = (0..80)
        .map(|i| {
            let v = 1 + i % 3;
            json!({"a":if i%2==0{v}else{0},"b":if i%2==1{v}else{0},"t":v})
        })
        .collect::<Vec<_>>();
    let draft = vec![json!({"a":2,"b":3,"t":3})];
    for i in [0, 1, 40, 41] {
        let out = discover(history.clone(), draft.clone());
        assert!(
            !out["suggestions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["kind"] == "sum")
        );
        history[i] = json!({"a":2,"b":3,"t":5});
    }
    let out = discover(history, draft);
    assert_eq!(check(&out, "sum", &["a", "b", "t"])["violations"], 1);
}

#[test]
fn declared_mapping_direction_distinguishes_unknown_keys_from_wrong_values() {
    let history=(0..80).map(|i|json!({"country":(["A","B"][i%2]),"currency":(["USD","GBP"][i%2]),"unique":format!("row-{i}")})).collect::<Vec<_>>();
    let mut args =
        json!({"history":history,"current":[{"country":"C","currency":"USD","unique":"new"}]});
    let run = |v: &Value| invoke("relationships", v.clone()).unwrap();
    assert_eq!(run(&args)["status"], "review");
    args["mapping_directions"] = json!([["country", "currency"]]);
    let unseen = run(&args);
    assert_eq!(unseen["status"], "inconclusive");
    assert_eq!(unseen["validated"], 1);
    assert_eq!(unseen["suggestions"][0]["unsupported"], 1);
    assert_eq!(unseen["affected_rows"], 0);
    args["current"][0]["country"] = json!("B");
    assert_eq!(run(&args)["affected_rows"], 1);
    args["current"][0]["country"] = json!("A");
    args["mapping_directions"] = json!([["unique", "country"]]);
    let unsupported = run(&args);
    assert_eq!(unsupported["validated"], 2);
    assert_eq!(
        unsupported["unverified_directions"],
        json!([["unique", "country"]])
    );
    assert_eq!(unsupported["status"], "inconclusive");
    for bad in [
        json!([["missing", "country"]]),
        json!([["country", "country"]]),
        json!([["country", "currency"], ["currency", "country"]]),
        json!([["country", "currency"], ["country", "currency"]]),
    ] {
        args["mapping_directions"] = bad;
        assert!(invoke("relationships", args.clone()).is_err());
    }
}
