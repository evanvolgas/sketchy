use std::{process::Stdio, time::Duration};

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use serde_json::{Value, json};
use sketchy::{operations, server::router};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::Command,
    time::timeout,
};
use tower::ServiceExt;

fn sample() -> Value {
    json!({
        "policy":{
            "series":"invoices.lines.price.v1",
            "layout":{"column":"price","cuts":[0,1,2,5,10,100]},
            "train":8, "min_rows":200, "period":7,
            "open_after":2, "close_after":2,
            "rules":[{"signal":"shape","threshold":0.12,"action":"review"}]
        },
        "tick":0,
        "csv":"price\n3\n0\n"
    })
}

async fn request(
    path: &str,
    body: Option<String>,
    host: &str,
    origin: Option<&str>,
) -> (StatusCode, Value) {
    let mut request = Request::builder()
        .method(if body.is_some() { "POST" } else { "GET" })
        .uri(path)
        .header(header::HOST, host)
        .header(header::CONTENT_TYPE, "application/json");
    if let Some(origin) = origin {
        request = request.header(header::ORIGIN, origin);
    }
    let request = request.body(Body::from(body.unwrap_or_default())).unwrap();
    let response = router().unwrap().oneshot(request).await.unwrap();
    let status = response.status();
    if status.is_success() {
        assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");
    }
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
async fn http_catalog_and_profile_match_library() {
    let (status, body) = request("/health", None, "localhost:1234", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"], "ok");
    let (status, body) = request("/v1/tools", None, "127.0.0.1", None).await;
    assert_eq!(status, StatusCode::OK);
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.len(), operations::catalog().len());
    for op in operations::catalog() {
        let tool = tools.iter().find(|x| x["name"] == op.name).unwrap();
        assert_eq!(tool["inputSchema"], op.schema);
        assert_eq!(tool["annotations"]["readOnlyHint"], true);
    }
    let (status, result) =
        request("/v1/profile", Some(sample().to_string()), "localhost", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(result, operations::invoke("profile", sample()).unwrap());
    assert_eq!(result["bins"], json!([0, 1, 0, 1, 0, 0, 0]));
}

#[tokio::test]
async fn http_rejects_browser_and_invalid_requests() {
    for (path, body, host, origin, expected) in [
        (
            "/v1/profile",
            "{}".to_string(),
            "localhost",
            Some("null"),
            403,
        ),
        ("/v1/profile", "{}".to_string(), "other.example", None, 403),
        ("/v1/profile", "{}".to_string(), "localhost", None, 422),
        ("/v1/profile", "[]".to_string(), "localhost", None, 422),
        ("/v1/profile", "{".to_string(), "localhost", None, 400),
        (
            "/v1/profile",
            " ".repeat(2 * 1024 * 1024 + 1),
            "localhost",
            None,
            413,
        ),
        ("/v1/unknown", "{}".to_string(), "localhost", None, 404),
    ] {
        let (status, response) = request(path, Some(body), host, origin).await;
        assert_eq!(status.as_u16(), expected);
        assert!(response["error"].is_string());
    }
}

#[tokio::test]
async fn stdio_discovery_execution_and_validation() {
    timeout(Duration::from_secs(15), async {
        let mut child = Command::new(env!("CARGO_BIN_EXE_sketchy"))
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let mut tx = child.stdin.take().unwrap();
        let mut rx = BufReader::new(child.stdout.take().unwrap()).lines();
        let learning = sketchy::demo::learning_request();
        let fit = operations::invoke("learn",learning.clone()).unwrap();
        let shadow = json!({"policy":fit["policy"],"reference":fit["reference"],
            "windows":[{"series":learning["series"],"layout":learning["layout"],"tick":140,"complete":true,"bins":[600,300],"nulls":300,"invalid":0}]});
        let requests = [
            json!({"id":1, "method":"initialize", "params":{
                "protocolVersion":"2025-11-25","capabilities":{},
                "clientInfo":{"name":"test","version":"1"}}}),
            json!({"method":"notifications/initialized"}),
            json!({"id":2, "method":"tools/list"}),
            json!({"id":3, "method":"tools/call","params":{"name":"profile","arguments":sample()}}),
            json!({"id":4, "method":"tools/call","params":{"name":"profile","arguments":{}}}),
            json!({"id":5, "method":"tools/call","params":{"name":"unknown","arguments":{}}}),
            json!({"id":6, "method":"tools/list","params":{"cursor":"stale"}}),
            json!({"id":7, "method":"tools/call","params":{"name":"audit_release","arguments":serde_json::from_str::<Value>(include_str!("../examples/wap/release.json")).unwrap()}}),
            json!({"id":8, "method":"tools/call","params":{"name":"shape_check","arguments":serde_json::from_str::<Value>(include_str!("../examples/shape.json")).unwrap()}}),
            json!({"id":9, "method":"tools/call","params":{"name":"alert_preview","arguments":serde_json::from_str::<Value>(include_str!("../examples/alerts.json")).unwrap()}}),
            json!({"id":10, "method":"tools/call","params":{"name":"learn","arguments":learning}}),
            json!({"id":11, "method":"tools/call","params":{"name":"shadow","arguments":shadow}}),
        ];
        for mut req in requests {
            req["jsonrpc"] = json!("2.0");
            tx.write_all(format!("{req}\n").as_bytes()).await.unwrap();
            let Some(id) = req["id"].as_u64() else {
                continue;
            };
            let line = rx.next_line().await.unwrap().expect("response before EOF");
            let reply: Value = serde_json::from_str(&line).expect("stdout must be JSON-RPC");
            assert_eq!(reply["id"], id);
            let result = &reply["result"];
            match id {
                1 => {
                    assert_eq!(result["serverInfo"]["name"], "sketchy");
                    assert!(result["capabilities"]["tools"].is_object());
                }
                2 => {
                    let (_, http) = request("/v1/tools", None, "localhost", None).await;
                    assert_eq!(result["tools"], http["tools"]);
                }
                3 => {
                    let expected = operations::invoke("profile", sample()).unwrap();
                    assert_eq!(result["structuredContent"], expected);
                    let text = result["content"][0]["text"].as_str().unwrap();
                    assert_eq!(serde_json::from_str::<Value>(text).unwrap(), expected);
                }
                4 => assert_eq!(result["isError"], true),
                5 | 6 => assert_eq!(reply["error"]["code"], -32602),
                7 => {
                    let r=&result["structuredContent"];
                    assert_eq!(r["verdict"], "reject");
                    assert_eq!(r["receipts"]["orders"]["verdict"],"pass");
                    assert_eq!(r["receipts"]["payments"]["verdict"],"pass");
                    assert_eq!(r["holds"],json!([]));
                },
                8..=11 => {
                    let name = req["params"]["name"].as_str().unwrap();
                    let body = req["params"]["arguments"].to_string();
                    let (status, http) = request(&format!("/v1/{name}"), Some(body), "localhost", None).await;
                    assert_eq!(status, StatusCode::OK);
                    assert_eq!(result["structuredContent"], http);
                    if id == 8 {
                        assert_eq!(http["original"]["status"], "unresolved");
                        assert_eq!(http["refined"]["status"], "at_or_above");
                    } else if id == 10 {
                        assert_eq!(http,fit);
                    } else if id == 11 {
                        assert_eq!(http["openings"],1);
                        assert_eq!(http["next_reference"]["through_tick"],140);
                    } else {
                        assert_eq!(http["dry_run"], true);
                        assert_eq!(http["events"][1]["route"], "page");
                        assert_eq!(http["events"][2]["route"], "resolve");
                    }
                }
                _ => unreachable!(),
            }
        }
        drop(tx);
        assert!(child.wait().await.unwrap().success());
    })
    .await
    .expect("stdio handshake and EOF should finish");
}

#[tokio::test]
async fn current_stdio_protocol_accepts_inline_metadata() {
    timeout(Duration::from_secs(15), async {
        let mut child = Command::new(env!("CARGO_BIN_EXE_sketchy"))
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let mut tx = child.stdin.take().unwrap();
        let mut rx = BufReader::new(child.stdout.take().unwrap()).lines();
        for (id, method) in [(1, "server/discover"), (2, "tools/call")] {
            let mut req = json!({"id":id, "jsonrpc":"2.0", "method":method, "params":{"_meta":{
                "io.modelcontextprotocol/protocolVersion":"2026-07-28",
                "io.modelcontextprotocol/clientCapabilities":{},
                "io.modelcontextprotocol/clientInfo":{"name":"test","version":"1"}
            }}});
            if id == 2 {
                req["params"]["name"] = json!("profile");
                req["params"]["arguments"] = sample();
            }
            tx.write_all(format!("{req}\n").as_bytes()).await.unwrap();
            let line = rx.next_line().await.unwrap().expect("response before EOF");
            let reply: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(reply["id"], id);
            let result = &reply["result"];
            assert_eq!(result["resultType"], "complete", "{reply}");
            if id == 1 {
                assert!(result["capabilities"]["tools"].is_object());
            } else {
                assert_eq!(
                    result["structuredContent"],
                    operations::invoke("profile", sample()).unwrap()
                );
            }
        }
        drop(tx);
        assert!(child.wait().await.unwrap().success());
    })
    .await
    .expect("MCP should finish");
}

async fn post(op: &str, args: Value) -> Value {
    let (status, result) = request(
        &format!("/v1/{op}"),
        Some(args.to_string()),
        "localhost",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{op} failed: {result}");
    result
}

#[tokio::test]
async fn http_round_trip_aggregate_to_scored_incident() {
    let mut policy = sample()["policy"].clone();
    policy["train"] = json!(1);
    policy["period"] = json!(1);
    policy["rules"] = json!([{"signal":"nulls","threshold":0.1,"action":"incident"}]);
    let plan = json!({"dialect":"postgres","relation":"invoices","tick_column":"window_id"});
    let sql = post("sql_plan", json!({"policy":policy,"plan":plan,"tick":0})).await;
    assert!(sql["sql"].as_str().unwrap().contains("invoices"));
    let mut windows = Vec::new();
    for tick in 0..4 {
        let nulls = if tick == 0 || tick == 3 { 0 } else { 150 };
        let row = json!([1000, nulls, 0, 0, 0, 0, 1000 - nulls, 0, 0, 0]);
        windows.push(
            post(
                "decode",
                json!({"policy":policy,"plan":plan,"tick":tick,"complete":true,"row":row}),
            )
            .await,
        );
    }
    let evidence = post(
        "compare",
        json!({"policy":policy,"reference":windows[0],"current":windows[1]}),
    )
    .await;
    assert_eq!(evidence["nulls"], json!(0.15));
    let replay = post("replay", json!({"policy":policy,"windows":windows})).await;
    assert_eq!(replay["decisions"][2]["transition"], "opened");
    let ranking = post(
        "calibrate",
        json!({
            "candidates":[policy], "windows":windows, "labels":[{"first":1,"last":2}],
            "costs":{"miss":10,"false_open":1,"late_tick":0.25,"false_active_tick":0.1},
            "max_misses":0,"max_false_opens":0
        }),
    )
    .await;
    assert_eq!(ranking["selected"], 0);
    assert_eq!(ranking["scores"][0]["delay_ticks"], 1);
}

#[tokio::test]
async fn http_audit_and_recheck_match_actual_manifest() {
    let a: Value = serde_json::from_str(include_str!("../examples/wap/audit.json")).unwrap();
    let r = post("audit", a.clone()).await;
    assert_eq!(r["verdict"], "pass");
    let recheck = post(
        "recheck",
        json!({"audit":a,"audit_id":r["audit_id"],"current":r["identity"]}),
    )
    .await;
    assert_eq!(recheck["eligible"], true);
    assert_eq!(recheck["atomic_check_still_required"], true);
    let release: Value =
        serde_json::from_str(include_str!("../examples/wap/release.json")).unwrap();
    let reject = post("audit_release", release.clone()).await;
    assert_eq!(reject["verdict"], "reject");
    assert_eq!(reject["holds"], json!([]));
    let mut demo = release;
    demo["checks"]["orphan_payment_keys"] = json!(0);
    assert_eq!(post("audit_release", demo).await["verdict"], "pass");
    let (status, _) = request(
        "/v1/audit",
        Some(r#"{"checks":{"x":2,"x":0}}"#.into()),
        "localhost",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn http_diagnoses_hidden_changes() {
    let setup = post("describe", json!({"column":"x","csv":"x\n1\n2\n3\n"})).await;
    assert_eq!(setup["quantiles"]["p50"], 2.);
    let joint=post("joint",json!({"rows":["red","blue"],"columns":["A","B"],"reference":[[90,10],[10,90]],"current":[[10,90],[90,10]]})).await;
    assert_eq!(joint["row_tv"], 0.);
    assert_eq!(joint["column_tv"], 0.);
    assert_eq!(joint["joint_tv"], 0.8);
    let mix=post("mix",json!({
        "min_trials":10,
        "reference":{"complete":true,"events":46,"trials":100,"groups":[{"id":"a","events":1,"trials":10},{"id":"b","events":45,"trials":90}]},
        "current":{"complete":true,"events":24,"trials":100,"groups":[{"id":"a","events":18,"trials":90},{"id":"b","events":6,"trials":10}]}
    })).await;
    assert_eq!(mix["reversal"], true);
    let policy: Value =
        serde_json::from_str(include_str!("../examples/stream-policy.json")).unwrap();
    let windows:Vec<_>=(0..5).map(|tick| {
        let n=if tick==0 {0} else {4};
        json!({"series":policy["series"],"layout":policy["layout"],"tick":tick,"complete":true,"bins":[100-n,0],"nulls":n,"invalid":0})
    }).collect();
    let drift=post("gradual",json!({"policy":policy,"windows":windows,"signal":"nulls","direction":"increase","lookback":4,"allowance":0.01,"threshold":0.07})).await;
    assert_eq!(drift["static_breach_ticks"], 0);
    assert_eq!(drift["crossings"][0]["tick"], 3);
}

#[tokio::test]
async fn agent_sees_only_the_configured_release_snapshot() {
    timeout(Duration::from_secs(20), async {
        let file = std::env::temp_dir().join(format!("sketchy-brief-{}.json", std::process::id()));
        let mut fixture = std::fs::File::create_new(&file).unwrap();
        std::io::Write::write_all(&mut fixture, include_bytes!("../examples/wap/release.json"))
            .unwrap();
        drop(fixture);
        let cli = Command::new(env!("CARGO_BIN_EXE_sketchy"))
            .arg("brief")
            .stdin(std::fs::File::open(&file).unwrap())
            .output()
            .await
            .unwrap();
        assert!(cli.status.success());
        let expected: Value = serde_json::from_slice(&cli.stdout).unwrap();
        assert_eq!(expected["verdict"], "reject");
        assert!(!expected.to_string().contains("candidate_digest"));
        let mut proc = Command::new(env!("CARGO_BIN_EXE_sketchy"))
            .arg("mcp")
            .env("SKETCHY_RELEASE", &file)
            .env("SKETCHY_TOOLS", "release_brief")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let mut tx = proc.stdin.take().unwrap();
        let mut rx = BufReader::new(proc.stdout.take().unwrap()).lines();
        for (method, extra) in [
            ("tools/list", json!({})),
            ("tools/call", json!({"name":"profile","arguments":sample()})),
        ] {
            let mut params = json!({"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28",
                "io.modelcontextprotocol/clientCapabilities":{},
                "io.modelcontextprotocol/clientInfo":{"name":"test","version":"1"}}});
            params
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let req = json!({"id":10,"jsonrpc":"2.0","method":method,"params":params});
            tx.write_all(format!("{req}\n").as_bytes()).await.unwrap();
            let line = rx.next_line().await.unwrap().unwrap();
            let reply: Value = serde_json::from_str(&line).unwrap();
            if method == "tools/list" {
                let tools = reply["result"]["tools"].as_array().unwrap();
                assert_eq!(tools.len(), 1);
                assert_eq!(tools[0]["name"], "release_brief");
            } else {
                assert_eq!(reply["error"]["message"], "unknown tool");
            }
        }
        for (i, args) in [
            json!({}),
            json!({"path":"another.json"}),
            json!({"receipt_digest":"stale"}),
        ]
        .iter()
        .enumerate()
        {
            let req = json!({"id":i,"jsonrpc":"2.0","method":"tools/call","params":{
                "_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28",
                "io.modelcontextprotocol/clientCapabilities":{},
                "io.modelcontextprotocol/clientInfo":{"name":"test","version":"1"}},
                "name":"release_brief","arguments":args}});
            tx.write_all(format!("{req}\n").as_bytes()).await.unwrap();
            let line = rx.next_line().await.unwrap().unwrap();
            let reply: Value = serde_json::from_str(&line).unwrap();
            if i == 0 {
                std::fs::remove_file(&file).unwrap();
                assert_eq!(reply["result"]["structuredContent"], expected, "{reply}");
            } else {
                assert_eq!(reply["result"]["isError"], true, "{reply}");
            }
        }
        drop(tx);
        assert!(proc.wait().await.unwrap().success());
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn ambiguous_wire_evidence_cannot_produce_a_pass() {
    let release: Value =
        serde_json::from_str(include_str!("../examples/wap/release.json")).unwrap();
    let ambiguous = |wire: String| {
        wire.replace(
            r#""orphan_payment_keys":3"#,
            r#""orphan_payment_keys":3,"orphan_payment_\u006beys":0"#,
        )
    };
    let body = ambiguous(release.to_string());
    assert_ne!(body, release.to_string());
    let (status, _) = request("/v1/audit_release", Some(body), "localhost", None).await;
    assert!(status.is_client_error());

    for inline in [false, true] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_sketchy"))
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let mut tx = child.stdin.take().unwrap();
        let mut request = json!({"jsonrpc":"2.0","method":"tools/call","id":2,
            "params":{"name":"audit_release","arguments":release}});
        if inline {
            request["params"]["_meta"] = json!({
                "io.modelcontextprotocol/protocolVersion":"2026-07-28",
                "io.modelcontextprotocol/clientCapabilities":{},
                "io.modelcontextprotocol/clientInfo":{"name":"test","version":"1"}
            });
        } else {
            let init = json!({"jsonrpc":"2.0","method":"initialize","id":1,
                "params":{"protocolVersion":"2025-11-25","capabilities":{},
                "clientInfo":{"name":"test","version":"1"}}});
            tx.write_all(format!("{init}\n").as_bytes()).await.unwrap();
            let mut rx = BufReader::new(child.stdout.take().unwrap());
            let mut line = String::new();
            timeout(Duration::from_secs(10), rx.read_line(&mut line))
                .await
                .unwrap()
                .unwrap();
            assert!(line.contains("serverInfo"));
            child.stdout = Some(rx.into_inner());
            tx.write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
                .await
                .unwrap();
        }
        let wire = ambiguous(request.to_string());
        tx.write_all(format!("\u{feff}{wire}\n").as_bytes())
            .await
            .unwrap();
        let result = timeout(Duration::from_secs(10), child.wait_with_output())
            .await
            .unwrap()
            .unwrap();
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("duplicate JSON key"));
        assert!(result.stdout.is_empty());
    }
}

#[test]
fn server_rejects_invalid_or_unavailable_tool_selection() {
    for list in [
        "",
        "profile,",
        "profile, profile",
        "unknown",
        "release_brief",
    ] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_sketchy"))
            .arg("mcp")
            .env_remove("SKETCHY_RELEASE")
            .env("SKETCHY_TOOLS", list)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{list}");
        assert!(String::from_utf8_lossy(&out.stderr).contains("SKETCHY_TOOLS"));
        assert!(out.stdout.is_empty());
    }
}
