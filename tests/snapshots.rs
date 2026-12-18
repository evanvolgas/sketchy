use serde_json::{Value, json};
use sketchy::{operations::invoke, snapshots::collect};
use std::{
    io::Write,
    process::{Command, Output, Stdio},
};

const POST: &str = "[\"alice\",\"90\"]\n[\"bob\",\"110\"]";
const PRE: &str = "[\"alice\",\"100\"]\n[\"bob\",\"100\"]";
const CONTENT: &str = "4d5315e564ba84b0ccadf374b70a3a5f425cdb36abe688339d969ef6ab250022";

fn export(id: &str, at: &str, rows: &str) -> String {
    let header = json!({"id":id,"position":at,"lineage":"shop","dataset":"balances",
        "keys":["account"],"fields":["cents"],"rows":2,"complete":true});
    format!("{header}\n{rows}")
}
fn receipt(id: &str, at: &str, rows: &str) -> Value {
    serde_json::to_value(collect(export(id, at, rows).as_bytes()).unwrap()).unwrap()
}
fn valid() -> Value {
    json!({"expected":{"position":"42","lineage":"shop","dataset":"balances",
        "keys":["account"],"fields":["cents"],"source_rows":2},
        "source":receipt("a","42",POST),"replica":receipt("b","42",POST),"restore":receipt("c","42",POST)})
}
fn check(v: &Value) -> Value {
    invoke("check_snapshots", v.clone()).unwrap()
}
fn run(args: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_sketchy"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn compare_both_copies_to_the_source() {
    let mut v = valid();
    assert_eq!(v["source"]["content_digest"], CONTENT);
    for (a, b, want) in [
        (POST, POST, "pass"),
        (PRE, PRE, "reject"),
        (POST, PRE, "reject"),
    ] {
        v["replica"] = receipt("b", "42", a);
        v["restore"] = receipt("c", "42", b);
        let out = run(&["gate", "snapshots"], &v.to_string());
        assert_eq!(out.status.success(), want == "pass");
        let actual: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(actual, check(&v));
        assert_eq!(actual["verdict"], want);
    }
    v["replica"] = Value::Null;
    let d = check(&v);
    assert_eq!(d["verdict"], "reject");
    assert_eq!(d["holds"].as_array().unwrap().len(), 1);
    v["restore"] = receipt("c", "41", PRE);
    assert_eq!(check(&v)["verdict"], "hold");
}

#[test]
fn evidence_must_be_comparable_and_bound_to_the_header() {
    for r in [
        receipt("a", "42", POST),
        receipt("b", "42", POST),
        receipt("c", "43", POST),
        Value::Null,
    ] {
        let mut v = valid();
        v["restore"] = r;
        assert_eq!(check(&v)["verdict"], "hold");
    }
    let mut v = valid();
    v["restore"] = receipt("c", "41", POST);
    v["restore"]["snapshot"]["position"] = json!("42");
    assert_eq!(check(&v)["verdict"], "hold");
    v["expected"]["source_rows"] = json!(3);
    assert!(check(&v)["matched"].as_array().unwrap().is_empty());
    v["expected"].as_object_mut().unwrap().remove("lineage");
    assert!(invoke("check_snapshots", v).is_err());
}

#[test]
fn exact_strings_and_complete_exports_only() {
    for bad in [
        "",
        r#"["x","0"]"#,
        "[\"alice\",null]\n[\"alice\",\"1\"]",
        "[\"b\",\"0\"]\n[\"a\",\"1\"]",
        "[null,\"0\"]\n[\"b\",\"1\"]",
        "[\"a\",1]\n[\"b\",\"1\"]",
        "[\"a\"]\n[\"b\",\"1\"]",
        &format!("{POST}\n\n"),
        &" ".repeat((1 << 20) + 1),
    ] {
        assert!(collect(export("a", "42", bad).as_bytes()).is_err());
    }
    let empty = export("a", "42", "").replace("\"rows\":2", "\"rows\":0");
    assert!(collect(empty.as_bytes()).is_ok());
    assert!(collect(empty.replace("true", "false").as_bytes()).is_err());
    assert!(
        collect(br#"["a","shop","42","balances",["account"],["cents"],0,true]"#.as_slice())
            .is_err()
    );
    let d = |x: &str| receipt("a", "42", &POST.replace("\"90\"", x))["content_digest"].clone();
    assert_ne!(d("null"), d("\"\""));
    assert_ne!(d("\"1\""), d("\"01\""));
    for (rows, pass) in [(POST, true), ("[\"alice\",bogus]", false)] {
        let out = run(&["snapshot"], &export("a", "42", rows));
        assert_eq!(out.status.success(), pass);
        assert_eq!(out.stdout.is_empty(), !pass);
        for stream in [&out.stdout, &out.stderr] {
            assert!(!String::from_utf8_lossy(stream).contains("alice"));
        }
    }
}

#[test]
fn optional_independent_digest_catches_a_shared_source_error() {
    let mut v = valid();
    v["expected"]["source_content_digest"] = json!(CONTENT);
    assert_eq!(check(&v)["source_digest_checked"], true);
    assert_eq!(check(&v)["verdict"], "pass");
    for role in ["source", "replica", "restore"] {
        v[role] = receipt(role, "42", PRE);
    }
    let d = check(&v);
    assert_eq!(d["matched"], json!(["replica", "restore"]));
    assert_eq!(d["verdict"], "reject");
    v["expected"]
        .as_object_mut()
        .unwrap()
        .remove("source_content_digest");
    assert_eq!(check(&v)["verdict"], "pass");
    assert_eq!(check(&v)["source_digest_checked"], false);
    for invalid in [Value::Null, json!(""), json!(CONTENT.to_uppercase())] {
        v["expected"]["source_content_digest"] = invalid;
        assert!(invoke("check_snapshots", v.clone()).is_err());
    }
    v["expected"] = json!(["shop", "42", "balances", ["account"], ["cents"], 2, CONTENT]);
    assert!(invoke("check_snapshots", v).is_err());
}

#[test]
fn local_diff_joins_by_key_validates_tails_and_names_only_fields() {
    use sketchy::snapshots::diff;
    let a = export("a", "42", POST);
    let b = export("b", "42", "[\"bob\",null]\n[\"c\",\"90\"]");
    let d = diff(a.as_bytes(), b.as_bytes()).unwrap();
    assert_eq!(
        d["source_receipt_digest"],
        valid()["source"]["receipt_digest"]
    );
    assert_eq!(d["missing_keys"], 1);
    assert_eq!(d["extra_keys"], 1);
    assert_eq!(d["changed_rows"], 1);
    assert_eq!(d["changed_fields"], json!({"cents":1}));
    assert_eq!(
        d["first_difference"],
        json!({"source_line":2,"copy_line":null})
    );
    assert!(!d.to_string().contains("alice"));
    for bad in [format!("{b}\n\n"), export("b", "41", PRE), a.clone()] {
        assert!(diff(a.as_bytes(), bad.as_bytes()).is_err());
    }
}

#[test]
fn publisher_file_controls_required_fields_and_pin() {
    let mut copies = valid();
    let mut expected = copies.as_object_mut().unwrap().remove("expected").unwrap();
    let path = std::env::temp_dir().join(format!("sketchy-expected-{}.json", std::process::id()));
    let args = ["gate", "snapshots", path.to_str().unwrap()];
    let mut f = std::fs::File::create_new(&path).unwrap();
    f.write_all(expected.to_string().as_bytes()).unwrap();
    drop(f);
    let out = run(&args, &copies.to_string());
    assert!(out.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&out.stdout).unwrap(),
        check(&valid())
    );
    expected["fields"] = json!(["cents", "region"]);
    std::fs::write(&path, expected.to_string()).unwrap();
    let out = run(&args, &copies.to_string());
    assert!(!out.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&out.stdout).unwrap()["verdict"],
        "hold"
    );
    let out = run(&args, &valid().to_string());
    assert!(!out.status.success() && out.stdout.is_empty());
    expected["fields"] = json!(["cents"]);
    expected["source_content_digest"] = receipt("ledger", "42", PRE)["content_digest"].clone();
    std::fs::write(&path, expected.to_string()).unwrap();
    let out = run(&args, &copies.to_string());
    assert!(!out.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&out.stdout).unwrap()["verdict"],
        "reject"
    );
    std::fs::remove_file(&path).unwrap();
}
