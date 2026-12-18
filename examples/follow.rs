//! Read the journal through one long-lived MCP connection and verify each
//! scheduled close against the disposable publisher's independent JSONL log.
//! Usage: tail -n +1 -f .../log.jsonl | .../follow BIN .../journal.db 180
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, BufReader, Write},
    process::{Command, Stdio},
};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let bin = args.next().context("expected path to sketchy")?;
    let db = std::fs::canonicalize(args.next().context("expected SQLite journal")?)?;
    let limit = args
        .next()
        .context("expected number of closes")?
        .parse::<usize>()?;
    ensure!((1..=10000).contains(&limit), "invalid count");
    let mut child = Command::new(bin)
        .arg("mcp")
        .env_remove("SKETCHY_PG_DSN")
        .env("SKETCHY_JOURNAL", db)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut tx = child.stdin.take().context("stdin")?;
    let mut rx = BufReader::new(child.stdout.take().context("stdout")?).lines();
    let mut send = |mut msg: Value| -> Result<Value> {
        msg["jsonrpc"] = json!("2.0");
        writeln!(tx, "{msg}")?;
        if msg.get("id").is_none() {
            return Ok(Value::Null);
        }
        let response: Value = serde_json::from_str(&rx.next().context("no MCP reply")??)?;
        ensure!(
            response["id"] == msg["id"]
                && response.get("error").is_none()
                && response["result"]["isError"] != true,
            "MCP request failed at {}",
            msg["id"]
        );
        Ok(response["result"].clone())
    };
    send(
        json!({"id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"sketchy-observer","version":"1"}}}),
    )?;
    send(json!({"method":"notifications/initialized"}))?;
    let mut cursor = 2_u64;
    let mut log = io::stdin().lock().lines();
    for i in 0..limit {
        let row: Value = serde_json::from_str(&log.next().context("incomplete log")??)?;
        let tick = row["tick"].as_u64().context("missing tick")?;
        ensure!(tick == cursor + 1, "unexpected tick");
        let reply = send(
            json!({"id":i+2,"method":"tools/call","params":{"name":"journal_history",
            "arguments":{"name":"demo","all_ticks":true,"after_tick":cursor,"limit":1}}}),
        )?;
        let item = &reply["structuredContent"]["items"][0];
        ensure!(
            item["tick"] == tick
                && item["observation"] == row["observation"]
                && item["event"] == row["event"],
            "MCP observation differs at tick {tick}"
        );
        println!(
            "{}",
            json!({"tick":tick,"published":item["observation"]["published"],"event_id":item["event"]["event_id"]})
        );
        cursor = tick;
    }
    drop(tx);
    ensure!(child.wait()?.success(), "MCP process failed");
    Ok(())
}
