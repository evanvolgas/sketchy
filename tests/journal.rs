#![cfg(feature = "history")]
use serde_json::{Value, json};
use sketchy::journal::{Query, record};
use std::{fs, path::PathBuf, process::Command};
struct Temp(PathBuf);
impl Temp {
    fn path(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "sketchy-journal-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&path).unwrap();
        Self(path.join("state.db"))
    }
    fn record(&self, body: Value) -> anyhow::Result<Value> {
        record(&self.0, "orders", serde_json::from_value(body)?)
    }
    fn history(&self, after: u64, all: bool) -> Value {
        serde_json::from_value::<Query>(
            json!({"name":"orders","after_tick":after,"all_ticks":all,"limit":2}),
        )
        .unwrap()
        .read(&self.0)
        .unwrap()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(self.0.parent().unwrap());
    }
}
fn example() -> Value {
    serde_json::from_str(include_str!("../examples/alerts.json")).unwrap()
}
fn part(range: std::ops::Range<usize>) -> Value {
    let mut input = example();
    input["observations"] = Value::Array(input["observations"].as_array().unwrap()[range].to_vec());
    input
}
#[test]
fn durable_restart_cursor_and_retries() {
    let temp = Temp::path("resume");
    let first = temp.record(part(0..2)).unwrap();
    assert_eq!(first["events"][0]["route"], "owner");
    let more = temp.record(part(1..5)).unwrap();
    assert_eq!(more["duplicates"], 1);
    assert_eq!(more["events"][0]["route"], "page");
    assert_eq!(more["state"]["active_since"], 2);
    let end = temp.record(part(5..6)).unwrap();
    assert_eq!(end["events"][0]["route"], "resolve");
    let retry = temp.record(example()).unwrap();
    assert_eq!(retry["events"], json!([]));
    assert_eq!(retry["duplicates"], 6);
    let page = temp.history(0, false);
    assert_eq!(page["items"][0]["event"], first["events"][0]);
    assert_eq!(page["after_tick"], 4);
    assert_eq!(page["more"], true);
    let page = temp.history(4, false);
    assert_eq!(page["items"][0]["event"], end["events"][0]);
    assert_eq!(page["more"], false);
    assert_eq!(page["after_tick"], 6);
    assert_eq!(temp.history(0, true)["items"][0]["event"], Value::Null);
}
#[test]
fn atomic_conflict_gap_and_policy_change() {
    let temp = Temp::path("atomic");
    temp.record(part(0..1)).unwrap();
    let mut changed = part(0..2);
    changed["observations"][0]["reason"] = json!("altered history");
    assert!(temp.record(changed).is_err());
    let mut changed = part(1..3);
    changed["observations"][1]["tick"] = json!(5);
    assert!(temp.record(changed).is_err());
    assert_eq!(temp.history(0, true)["state"]["tick"], 1);
    let mut renamed = example();
    renamed["owner"] = json!("someone-else");
    assert!(temp.record(renamed).is_err());
    assert_eq!(temp.record(part(1..6)).unwrap()["written"], 5);
}
#[test]
fn one_writer_wins_duplicate_race() {
    let temp = Temp::path("race");
    let counts = std::thread::scope(|s| {
        let handles: Vec<_> = (0..8)
            .map(|_| s.spawn(|| temp.record(example()).unwrap()["written"].as_u64().unwrap()))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum::<u64>()
    });
    assert_eq!(counts, 6);
}
#[test]
fn cannot_read_unrelated_database_or_create_on_lookup() {
    let temp = Temp::path("foreign");
    let read = || {
        serde_json::from_value::<Query>(json!({"name":"orders"}))
            .unwrap()
            .read(&temp.0)
    };
    assert!(read().is_err());
    assert!(!temp.0.exists());
    rusqlite::Connection::open(&temp.0)
        .unwrap()
        .execute_batch("CREATE TABLE user_rows(value TEXT);")
        .unwrap();
    let before = fs::read(&temp.0).unwrap();
    assert!(temp.record(example()).is_err());
    assert!(read().is_err());
    assert_eq!(before, fs::read(&temp.0).unwrap());
}
#[test]
fn opt_in_mcp_exposes_history_without_path_selection() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::Stdio;
    let temp = Temp::path("mcp");
    temp.record(example()).unwrap();
    let fit = sketchy::operations::invoke("learn", sketchy::demo::learning_request()).unwrap();
    sketchy::learn::watch::init(&temp.0, "orders", fit).unwrap();
    let mut proc = Command::new(env!("CARGO_BIN_EXE_sketchy"))
        .arg("mcp")
        .env("SKETCHY_JOURNAL", &temp.0)
        .env("SKETCHY_WATCH", &temp.0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut tx = proc.stdin.take().unwrap();
    let mut rx = BufReader::new(proc.stdout.take().unwrap()).lines();
    for msg in [
        json!({"id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}),
        json!({"method":"notifications/initialized"}),
        json!({"id":2,"method":"tools/call","params":{"name":"journal_history","arguments":{"name":"orders"}}}),
        json!({"id":3,"method":"tools/call","params":{"name":"journal_history","arguments":{"name":"orders","path":"other"}}}),
        json!({"id":4,"method":"tools/call","params":{"name":"watch_history","arguments":{"name":"orders"}}}),
        json!({"id":5,"method":"tools/call","params":{"name":"watch_history","arguments":{"name":"orders","path":"other"}}}),
    ] {
        let mut req = msg;
        req["jsonrpc"] = json!("2.0");
        writeln!(tx, "{req}").unwrap();
        if let Some(id) = req["id"].as_u64() {
            let reply: Value = serde_json::from_str(&rx.next().unwrap().unwrap()).unwrap();
            if id == 2 {
                assert_eq!(
                    reply["result"]["structuredContent"]["items"][1]["event"]["route"],
                    "page"
                )
            }
            if id == 4 {
                assert_eq!(reply["result"]["structuredContent"]["through_tick"], 139);
            }
            if id == 3 || id == 5 {
                assert_eq!(reply["result"]["isError"], true)
            }
        }
    }
    drop(tx);
    assert!(proc.wait().unwrap().success());
}

#[test]
fn recovery_confirmation_survives_restart_retry_and_relapse() {
    let temp = Temp::path("recovery");
    let mut start = part(0..2);
    start["recovery_ticks"] = json!(2);
    assert_eq!(temp.record(start).unwrap()["events"][0]["route"], "owner");
    let ok = |tick| {
        let mut req = part(5..6);
        req["recovery_ticks"] = json!(2);
        req["observations"][0]["tick"] = json!(tick);
        req
    };
    let first = temp.record(ok(3)).unwrap();
    assert_eq!(first["events"], json!([]));
    assert_eq!(first["state"]["last_good_tick"], 0);
    assert_eq!(first["state"]["recovery_progress"], 1);
    assert_eq!(temp.record(ok(3)).unwrap()["duplicates"], 1);
    assert!(temp.record(part(3..4)).is_err());
    let mut relapse = ok(4);
    relapse["observations"][0]["incident"] = Value::Null;
    let page = temp.record(relapse).unwrap();
    assert_eq!(page["events"][0]["route"], "page");
    assert_eq!(page["events"][0]["age_ticks"], 4);
    assert_eq!(page["events"][0]["episode_start"], 2);
    assert_eq!(temp.record(ok(5)).unwrap()["events"], json!([]));
    let end = temp.record(ok(6)).unwrap();
    assert_eq!(end["events"][0]["route"], "resolve");
    assert_eq!(end["state"]["last_good_tick"], 6);
    assert_eq!(temp.record(ok(7)).unwrap()["state"]["last_good_tick"], 7);
}

#[test]
fn scoped_recovery_requires_new_publications_across_restarts() {
    use sketchy::operations::invoke;
    let temp = Temp::path("scoped");
    let publish = |tick: u64, generation: u64| {
        let mut audit: Value =
            serde_json::from_str(include_str!("../examples/wap/audit.json")).unwrap();
        audit["tick"] = json!(tick);
        audit["revision"]["base_generation"] = json!(generation - 1);
        audit["revision"]["base_revision"] = json!(format!("rev-{}", generation - 1));
        audit["revision"]["candidate_revision"] = json!(format!("rev-{generation}"));
        let field = &mut audit["profiles"]["price_usd.v1"];
        field["candidate"]["tick"] = json!(tick);
        field["published"]["tick"] = json!(tick);
        for i in 0..2 {
            field["history"][i]["tick"] = json!(tick - 2 + i as u64);
        }
        let receipt = invoke("audit", audit).unwrap();
        invoke("release_observation", json!({
            "dataset":"orders", "scope":"day=2026-12-17", "tick":tick,
            "receipt":receipt,"incident":false,"impact_confirmed":false,
            "visible":{"identity":receipt["identity"],"audit_id":receipt["audit_id"],"generation":generation}
        })).unwrap()
    };
    let schedule = |obs: Value| {
        json!({
            "owner":"team","dataset":"orders","scope":"day=2026-12-17","last_good_tick":40,
            "warn_after_ticks":1,"page_after_ticks":2,"recovery_ticks":2,"observations":[obs]
        })
    };
    let missing = |tick| {
        schedule(json!({"tick":tick,"published":false,"incident":false,
        "impact_confirmed":false,"reason":"missing close"}))
    };
    temp.record(missing(41)).unwrap();
    let first = schedule(publish(42, 9));
    assert_eq!(
        temp.record(first.clone()).unwrap()["state"]["recovery_progress"],
        1
    );
    assert_eq!(temp.record(first).unwrap()["duplicates"], 1);
    assert!(temp.record(schedule(publish(43, 9))).is_err());
    let mut other = missing(43);
    other["scope"] = json!("other");
    assert!(temp.record(other).is_err());
    let still_open = temp.record(missing(43)).unwrap();
    assert_eq!(still_open["events"][0]["route"], "page");
    assert_eq!(still_open["state"]["last_good_tick"], 40);
    assert!(temp.record(schedule(publish(44, 8))).is_err());
    temp.record(schedule(publish(44, 10))).unwrap();
    let end = temp.record(schedule(publish(45, 12))).unwrap();
    assert_eq!(end["events"][0]["route"], "resolve");
    let read = temp.history(0, true);
    assert_eq!(read["observation_mode"], "scoped");
    assert_eq!(read["state"]["last_visible_generation"], 12);
}

#[test]
fn confirmed_distinct_reader_impact_can_repage_across_a_restart() {
    let temp = Temp::path("external");
    let observed = |tick, generation| {
        let mut req = part(0..1);
        let x = &mut req["observations"][0];
        x["tick"] = json!(tick);
        x["impact_confirmed"] = json!(true);
        x["impact_generation"] = json!(generation);
        req
    };
    let first = temp.record(observed(1, 83)).unwrap();
    assert_eq!(first["events"][0]["impact_generation"], 83);
    assert_eq!(temp.record(observed(2, 83)).unwrap()["events"], json!([]));
    assert!(temp.record(observed(3, 82)).is_err());
    assert_eq!(temp.history(0, false)["state"]["tick"], 2);
    let next = temp.record(observed(3, 84)).unwrap();
    assert_eq!(next["events"][0]["route"], "page");
    assert_eq!(next["events"][0]["episode_start"], 1);
    assert_ne!(
        next["events"][0]["event_id"],
        first["events"][0]["event_id"]
    );
    assert_eq!(temp.record(observed(3, 84)).unwrap()["duplicates"], 1);
    assert_eq!(temp.record(observed(4, 84)).unwrap()["events"], json!([]));
    assert!(temp.record(observed(5, 0)).is_err());
    let mut wrong = observed(5, 85);
    wrong["observations"][0]["impact_confirmed"] = json!(false);
    assert!(temp.record(wrong).is_err());
}

#[test]
fn watch_retries_preserve_the_checkpoint_and_review_across_batches() {
    use sketchy::{demo::learning_request, learn::watch, operations::invoke};
    let tmp = Temp::path("watch");
    let name = "orders";
    let mut req = learning_request();
    req["costs"] = json!({"miss":200.,"false_open":2.,"late_tick":0.1,"false_active_tick":1.});
    let fit = invoke("learn", req.clone()).unwrap();
    let init = |v| watch::init(&tmp.0, name, v);
    let append = |w: &[Value]| {
        serde_json::from_value::<watch::Batch>(json!({"windows":w}))
            .unwrap()
            .append(&tmp.0, name)
    };
    let read = |v| {
        serde_json::from_value::<watch::Query>(v)
            .unwrap()
            .read(&tmp.0)
    };
    assert!(init(json!({"status":"abstain"})).is_err());
    assert!(!tmp.0.exists());
    let start = init(fit.clone()).unwrap();
    assert_eq!(start["through_tick"], 139);
    assert_eq!(read(json!({"name":name})).unwrap()["entries"], json!([]));
    let mut windows = (140..180)
        .map(|tick| {
            let mut w = req["history"][tick % 70].clone();
            w["series"] = req["series"].clone();
            w["layout"] = req["layout"].clone();
            w["tick"] = json!(tick);
            w["complete"] = json!(tick != 174);
            if tick == 153 || tick == 154 {
                w["nulls"] = json!(500);
            }
            w
        })
        .collect::<Vec<_>>();
    assert!(append(&windows[1..2]).is_err());
    assert_eq!(append(&windows[..14]).unwrap()["openings"], 1);
    assert_eq!(append(&windows[..14]).unwrap()["inserted"], 0);
    windows[11]["nulls"] = json!(41);
    assert!(append(&windows[10..]).is_err());
    windows[11]["nulls"] = req["history"][11]["nulls"].clone();
    assert_eq!(init(fit.clone()).unwrap()["through_tick"], 153);
    let result = append(&windows[12..]).unwrap();
    assert_eq!(result["inserted"], 26);
    assert_eq!(result["openings"], 0);
    assert_eq!(result["replayed"], 2);
    let latest = read(json!({"name":name})).unwrap();
    assert_eq!(latest["entries"][0]["tick"], 150);
    assert!(latest.get("review").is_none());
    assert!(read(json!({"name":name,"incidents":[]})).is_err());
    assert!(read(json!({"name":name,"first":139,"last":178})).is_err());
    let incidents = json!([{"first":153,"last":154,"signal":"nulls"},{"first":174,"last":174}]);
    let batch = read(json!({"name":name,"first":140,"last":179,"incidents":incidents})).unwrap();
    let expected = invoke(
        "shadow",
        json!({"policy":fit["policy"],"reference":fit["reference"],"windows":windows,
        "feedback":{"costs":fit["costs"],"incidents":incidents}}),
    )
    .unwrap();
    assert_eq!(batch["review"], expected["review"]);
    assert_eq!(batch["review"]["missed"], 1);
    assert_eq!(batch["review"]["matched"], 1);
    assert_eq!(batch["entries"][13]["transition"], "opened");
    assert_eq!(batch["entries"][14]["transition"], Value::Null);
    assert!(batch["entries"][0].get("evidence").is_none());
    assert_eq!(read(json!({"name":name})).unwrap(), latest);
    let mut changed = fit;
    changed["budget"]["max_misses"] = json!(1);
    assert!(init(changed.clone()).is_err());
    changed["policy"]["period"] = json!(1);
    assert!(watch::init(&tmp.0, "other", changed).is_err());
}

#[test]
fn a_watched_trial_requires_identical_profiles_and_uses_the_incumbent_budget() {
    use sketchy::{demo::learning_request, learn::watch, operations::invoke};
    let tmp = Temp::path("trial");
    let req = learning_request();
    let fit = invoke("learn", req.clone()).unwrap();
    let mut window = req["history"][0].clone();
    window["tick"] = json!(140);
    window["complete"] = json!(true);
    window["series"] = req["series"].clone();
    window["layout"] = req["layout"].clone();
    for (name, extra) in [("current", 0), ("same", 0), ("different", 1)] {
        let mut model = fit.clone();
        if name != "current" {
            model["costs"]["miss"] = json!(0.5);
        }
        watch::init(&tmp.0, name, model).unwrap();
        let mut w = window.clone();
        w["nulls"] = json!(w["nulls"].as_u64().unwrap() + extra);
        serde_json::from_value::<watch::Batch>(json!({"windows":[w]}))
            .unwrap()
            .append(&tmp.0, name)
            .unwrap();
    }
    let read = |args| {
        serde_json::from_value::<watch::Query>(args)
            .unwrap()
            .read(&tmp.0)
    };
    let mut args = json!({"name":"current","compare_to":"same","first":140,"last":140});
    assert!(read(args.clone()).is_err());
    args["incidents"] = json!([{"first":140,"last":140}]);
    let report = read(args.clone()).unwrap();
    assert_eq!(report["candidate"]["cost"], 50.);
    assert_eq!(report["cost_change"], 0.);
    let diagnostic = &report["review_diagnostics"]["candidate"];
    assert_eq!(diagnostic["misses"]["no_breach"], json!([140]));
    assert_eq!(
        diagnostic.get("active_over_ten_percent"),
        Some(&Value::Null)
    );
    args["compare_to"] = json!("different");
    assert!(read(args).is_err());
}

#[test]
fn stream_commits_partial_windows_offsets_and_decisions_together() {
    use sketchy::{demo::learning_request, learn::watch, operations::invoke};
    let db = Temp::path("frames");
    let fit = invoke("learn", learning_request()).unwrap();
    watch::init(&db.0, "feed", fit.clone()).unwrap();
    let frame = |partition, offset, tick, payload: Value| {
        json!({
            "partition":partition,"offset":offset,"tick":tick,"payload":payload,
            "series":fit["policy"]["series"],"layout":fit["policy"]["layout"]
        })
    };
    let ingest = |frames: Value| -> anyhow::Result<Value> {
        serde_json::from_value::<watch::Frames>(json!({"partitions":2,"frames":frames}))?
            .ingest(&db.0, "feed")
    };
    let partial = frame(
        0,
        0,
        140,
        json!({"batch":{"bins":[300,150],"nulls":150,"invalid":0}}),
    );
    let close = |p, o, t| frame(p, o, t, json!({"watermark":{"rows":600}}));
    let a = json!([partial, close(0, 1, 140)]);
    let pending = ingest(a.clone()).unwrap();
    assert_eq!(pending["through_tick"], 139);
    assert_eq!(
        pending["stream"],
        json!({"next_offsets":[2,0],"next_tick":140,"pending":1})
    );
    assert_eq!(ingest(a).unwrap()["inserted"], 0);
    let mut b = partial.clone();
    b["partition"] = json!(1);
    let mut bad = b.clone();
    bad["payload"]["batch"]["cumulative"] = json!(true);
    assert!(ingest(json!([bad])).is_err());
    let gap = frame(0, 3, 141, json!("missing"));
    assert!(ingest(json!([b, close(1, 1, 140), gap])).is_err());
    let read = || {
        serde_json::from_value::<watch::Query>(json!({"name":"feed"}))
            .unwrap()
            .read(&db.0)
    };
    assert_eq!(read().unwrap()["stream"], pending["stream"]);
    let tail = json!([
        b,
        close(1, 1, 140),
        frame(1, 2, 141, json!("missing")),
        frame(0, 2, 141, json!({"watermark":{"rows":0}}))
    ]);
    let scored = ingest(tail.clone()).unwrap();
    assert_eq!(scored["through_tick"], 141);
    assert_eq!(scored["openings"], 1);
    assert_eq!(scored["entries"][1]["status"], "incomplete");
    assert_eq!(scored["entries"][1]["incident"], true);
    assert_eq!(scored["stream"]["pending"], 0);
    assert_eq!(ingest(tail).unwrap()["openings"], 0);
    let before = read().unwrap();
    assert_eq!(before["entries"], scored["entries"]);
    assert_eq!(before["stream"]["next_offsets"], json!([3, 3]));
    assert!(
        ingest(json!([partial])).unwrap()["entries"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert_eq!(read().unwrap(), before);
    assert!(ingest(json!([frame(0, 3, 140, json!("missing"))])).is_err());

    // Reusing a watch name or resending old inputs must not bless a
    // modified checkpoint, even if there are no new windows to score.
    rusqlite::Connection::open(&db.0)
        .unwrap()
        .execute(
            "UPDATE watches SET model=json_set(model,'$.state.stream.cursor.next_emit',999)",
            [],
        )
        .unwrap();
    assert!(read().is_err());
    assert!(watch::init(&db.0, "feed", fit).is_err());
    assert!(ingest(json!([partial])).is_err());
}

#[test]
fn the_whole_last_stream_batch_is_retryable_beyond_eight_offsets() {
    use sketchy::{demo::learning_request, learn::watch, operations::invoke};
    let db = Temp::path("long-frames");
    let fit = invoke("learn", learning_request()).unwrap();
    watch::init(&db.0, "feed", fit.clone()).unwrap();
    let frames = (0..30)
        .map(|i| {
            json!({"partition":0,"offset":i,"tick":140+i,
        "series":fit["policy"]["series"],"layout":fit["policy"]["layout"],"payload":"missing"})
        })
        .collect::<Vec<_>>();
    let send = |partitions, items: &[Value]| {
        serde_json::from_value::<watch::Frames>(json!({"partitions":partitions,"frames":items}))
            .unwrap()
            .ingest(&db.0, "feed")
    };
    assert_eq!(send(1, &frames).unwrap()["inserted"], 30);
    assert_eq!(send(1, &frames).unwrap()["inserted"], 0);
    assert_eq!(send(1, &frames[29..]).unwrap()["replayed_frames"], 1);
    let retry = send(1, &frames).unwrap();
    assert_eq!(retry["replayed_frames"], 30);
    assert_eq!(retry["accepted_frames"], 0);
    assert!(send(2, &frames).is_err());
    assert!(send(1, &frames[..1]).is_err());
}

#[test]
fn sqlite_special_names_must_not_acknowledge_volatile_writes() {
    use std::io::Write;
    use std::process::Stdio;
    let tmp = Temp::path("special");
    let dir = tmp.0.parent().unwrap();
    for name in [
        ":memory:",
        "file::memory:",
        "file:other?mode=memory",
        "file:other",
    ] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_sketchy"))
            .args(["journal", "record", name, "orders"])
            .current_dir(dir)
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(child.stdin.take().unwrap(), "{}", example()).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(!output.status.success());
        assert!(
            String::from_utf8(output.stderr)
                .unwrap()
                .contains("persistent database")
        );
        assert_eq!(fs::read_dir(dir).unwrap().count(), 0);
    }
}

#[test]
fn signed_zero_does_not_change_retry_identity() {
    use sketchy::{demo::learning_request, learn::watch, operations::invoke};
    let tmp = Temp::path("signed-zero");
    let mut req = learning_request();
    req["layout"]["cuts"] = json!([0.]);
    let fit = invoke("learn", req).unwrap();
    watch::init(&tmp.0, "direct", fit.clone()).unwrap();
    watch::init(&tmp.0, "stream", fit.clone()).unwrap();
    for cut in [-0.0, 0.0] {
        let layout = json!({"column":fit["policy"]["layout"]["column"],"cuts":[cut]});
        let windows=(140..152).map(|tick|json!({"tick":tick,"complete":false,"bins":[0,0],"nulls":0,"invalid":0,"series":fit["policy"]["series"],"layout":layout})).collect::<Vec<_>>();
        let frames=(140..152).map(|tick|json!({"partition":0,"offset":tick-140,"tick":tick,"payload":"missing","series":fit["policy"]["series"],"layout":layout})).collect::<Vec<_>>();
        let direct = serde_json::from_value::<watch::Batch>(json!({"windows":windows}))
            .unwrap()
            .append(&tmp.0, "direct")
            .unwrap();
        let stream =
            serde_json::from_value::<watch::Frames>(json!({"partitions":1,"frames":frames}))
                .unwrap()
                .ingest(&tmp.0, "stream")
                .unwrap();
        assert_eq!(direct["entries"], stream["entries"]);
    }
    let query = serde_json::from_value::<watch::Query>(
        json!({"name":"direct","compare_to":"stream","first":140,"last":151,"incidents":[]}),
    )
    .unwrap();
    assert_eq!(query.read(&tmp.0).unwrap()["cost_change"], 0.);
}

#[test]
fn redelivery_can_change_interleaving_but_never_partition_order() {
    use sketchy::{demo::learning_request, learn::watch, operations::invoke};
    let db = Temp::path("interleaved");
    let fit = invoke("learn", learning_request()).unwrap();
    watch::init(&db.0, "feed", fit.clone()).unwrap();
    let mut frames = Vec::new();
    for offset in 0..15 {
        for partition in 0..2 {
            frames.push(
                json!({"series":fit["policy"]["series"],"layout":fit["policy"]["layout"],
                "tick":140+offset,"partition":partition,"offset":offset,"payload":"missing"}),
            );
        }
    }
    let send = |v: &[Value]| {
        serde_json::from_value::<watch::Frames>(json!({"partitions":2,"frames":v}))
            .unwrap()
            .ingest(&db.0, "feed")
    };
    assert_eq!(send(&frames).unwrap()["inserted"], 15);
    frames.sort_by_key(|f| f["partition"].as_u64());
    let repeat = send(&frames).unwrap();
    assert_eq!(repeat["replayed_frames"], 30);
    assert_eq!(repeat["inserted"], 0);
    frames.swap(0, 1);
    assert!(send(&frames).is_err());
}
