use anyhow::{Context, Result, bail, ensure};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use sketchy::{Monitor, Policy, Window, arguments::Arguments, compare, operations, server, stream};
use std::{
    fs::File,
    io::{self, BufRead, Write},
};

const USAGE: &str = "Sketchy checks a staged data release before publication.

Try sketchy demo for an offline example. Use sketchy tools --list for MCP operations.

sketchy demo [--json]
sketchy demo learn [--request | --json]
sketchy embedding-fit OPTIONS.json FILE.jsonl
sketchy embedding-profile OPTIONS.json < vectors.jsonl
sketchy learn-csv SERIES TICK_COLUMN VALUE_COLUMN FILE.csv [OPTIONS.json]
sketchy mcp | serve [PORT] | tools [--list | NAME] | call OPERATION < request.json
sketchy watch init DB NAME < fit.json
sketchy watch append DB NAME < windows.json
sketchy watch ingest DB NAME < frames.json
sketchy watch read DB < query.json
sketchy journal record DB NAME < observations.json
sketchy journal read DB < query.json
sketchy pg-policy JOB.json [POLICY.json]
sketchy pg-audit JOB.json [POLICY.json TARGET_DIR EXIT_CODE]
sketchy dbt-check POLICY.json TARGET_DIR EXIT_CODE
sketchy snapshot < ordered.jsonl
sketchy snapshot diff SOURCE.jsonl COPY.jsonl
sketchy gate snapshots EXPECTED.json < copies.json
sketchy gate snapshots < check.json
sketchy gate [release] < audit.json
sketchy gate recheck PUBLISHER.json < audit.json
sketchy gate verify PUBLISHER.json < release.json
sketchy brief [QUERY.json] < release.json
sketchy describe COLUMN FILE.csv | profile POLICY TICK FILE.csv | compare POLICY BASE.csv CURRENT.csv
sketchy replay POLICY < windows.jsonl | stream POLICY PARTITIONS [EXPECTED_TICKS] < batches.jsonl";

fn help(command: Option<&str>) {
    println!("{USAGE}");
    let detail = match command {
        Some("embedding-fit") | Some("embedding-profile") => {
            "Use one numeric array per line. Supply the same options as embedding_fit or embedding_profile without vectors. Use trusted reference rows for fitting. Protect summaries, especially for small groups."
        }
        Some("snapshot") => {
            "Read one JSON Lines header with id, lineage, position, dataset, keys, fields, rows and complete. Then supply arrays of strings or nulls with non-null keys first, strictly ordered by UTF-8 key tuple. Use gate snapshots EXPECTED.json with only source, replica and restore receipts on stdin. Use snapshot diff for local diagnostics. A completed diff exits zero even when rows differ."
        }
        Some("learn-csv") => {
            "Use a numeric CSV sorted by consecutive integer ticks. Supply at least 48 complete windows. Shadow only. Check status and blockers before using a result."
        }
        Some("brief") => {
            "Summarize one release. Select output or limit. A positive offset requires the first receipt_digest. Use gate release for CI. Set SKETCHY_RELEASE to an absolute release request file before running mcp or serve to expose a fixed release_brief snapshot."
        }
        Some("gate") => {
            "Use gate for one audit or gate release for multiple outputs. Compare with protected publisher inputs using gate recheck PUBLISHER.json for one audit or gate verify PUBLISHER.json for a release. Only a pass exits zero."
        }
        Some("dbt-check") => {
            "Read manifest.json and run_results.json in TARGET_DIR. Supply the build exit code and an independent test policy. Only a pass exits zero."
        }
        Some("pg-audit") => {
            "Use SKETCHY_PG_DSN for one read-only PostgreSQL transaction. Supply all three dbt arguments when required. Only a pass exits zero."
        }
        Some("watch") => {
            r#"Use a successful learn result to initialize a local shadow watch. Append {"windows":[...]} or read {"name":"orders"}. Exact retries are safe. No alerts are sent."#
        }
        Some("journal") => {
            "Record observations from stdin or read a named schedule with a JSON query. These are proposed notifications only."
        }
        Some("mcp") => {
            "Use stdio for MCP. Set SKETCHY_TOOLS to a comma-separated list to limit discovery and calls."
        }
        Some("serve") => {
            "Bind the local unauthenticated HTTP API to 127.0.0.1. Default port 7070. Set SKETCHY_TOOLS to a comma-separated list to limit discovery and calls."
        }
        Some("call") => {
            "Use tools NAME to inspect an input schema. Success means execution completed. Check the verdict separately."
        }
        _ => {
            "The gate writes JSON to stdout and a decision summary to stderr. It never publishes or sends notifications."
        }
    };
    println!("\n{detail}");
}

fn decision(value: Value) -> Result<()> {
    let verdict = value["verdict"].as_str().context("no audit verdict")?;
    let reason = ["violations", "holds", "warnings"]
        .into_iter()
        .flat_map(|key| value[key].as_array().into_iter().flatten())
        .filter_map(|v| v.as_str())
        .next();
    let action = match verdict {
        "pass" if value.get("check_id").is_some() => {
            "supplied snapshots agree. Verify source coverage and transaction position"
        }
        "hold" if value.get("check_id").is_some() => {
            "obtain comparable receipts before relying on the copies"
        }
        "reject" if value.get("check_id").is_some() => {
            "investigate the divergent snapshot before relying on the copies"
        }
        "pass" if value.get("review_id").is_some() => {
            "dbt evidence complete. Verify the sealed rows"
        }
        "pass" => "eligible for a guarded publication",
        "hold" => "keep the previous release and verify missing evidence",
        _ => "keep the previous release and correct the draft",
    };
    let detail = reason
        .map(|text| {
            format!(
                " — {}",
                text.chars()
                    .filter(|c| !c.is_control())
                    .take(256)
                    .collect::<String>()
            )
        })
        .unwrap_or_default();
    eprintln!("{}{detail} — {action}", verdict.to_uppercase());
    if let Some(reason) = value
        .pointer("/collection/ledger_status/reason")
        .and_then(|v| v.as_str())
    {
        eprintln!("  Provisional ledger comparison only — {reason}");
    } else if let Some(d) = value.pointer("/collection/differences") {
        for (key, meaning) in [
            ("null_key_groups", "groups with a missing key"),
            ("missing_from_draft", "keys missing from the draft"),
            ("extra_in_draft", "unexpected keys in the draft"),
            ("ambiguous_keys", "shared keys with multiple records"),
            ("null_disagreements", "values missing on one side"),
            ("wrong_values", "different numeric values"),
        ] {
            if let Some(n) = d[key].as_u64().filter(|n| *n > 0) {
                eprintln!("  Ledger check — {meaning} = {n}");
            }
        }
        if d["wrong_values"].as_u64().is_some_and(|n| n > 0) {
            eprintln!(
                "  Unique numeric pairs — net change {} · sum of absolute differences {} (source units)",
                d["net_change"].as_str().unwrap_or("?"),
                d["absolute_change"].as_str().unwrap_or("?")
            );
        }
    }
    print_json(&value)?;
    ensure!(verdict == "pass", "release check did not pass");
    Ok(())
}

// Validate object keys before deserializing into a type that could discard duplicates.
fn read_json(input: impl io::Read) -> Result<Value> {
    Ok(serde_json::from_reader::<_, Arguments>(input)?.0)
}

fn json_file<T: DeserializeOwned>(path: &str) -> Result<T> {
    Ok(serde_json::from_value(read_json(File::open(path)?)?)?)
}

fn policy(path: &str) -> Result<Policy> {
    let policy: Policy = json_file(path)?;
    policy.validate()?;
    Ok(policy)
}

fn print_json(value: impl serde::Serialize) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &value)?;
    writeln!(out)?;
    Ok(())
}

fn tool(name: &str) -> Result<operations::Operation> {
    operations::catalog()
        .into_iter()
        .find(|op| op.name == name)
        .context("unknown operation, use tools --list")
}

fn tool_schema(op: operations::Operation) -> Value {
    json!({"name":op.name, "description":op.description, "inputSchema":op.schema})
}

fn invoke(name: &str) -> Result<Value> {
    operations::invoke(name, read_json(io::stdin().lock())?)
}

fn demo() -> Result<()> {
    let result = sketchy::demo::demo()?;
    let changed = &result["after_price_swap"];
    let verdict = |v: &Value| {
        v["verdict"]
            .as_str()
            .context("no demo verdict")
            .map(str::to_uppercase)
    };
    println!(
        "Orders release  ·  {} synthetic rows  ·  offline demo

1. dbt passed {} required tests on the draft.
2. Two prices swapped after the tests. The price histogram stayed identical.
3. {} — the ledger found {} wrong amounts. Keep the previous release visible.
   Net change {} cents · sum of absolute differences {} cents.
4. {} — after the correction, every amount reconciles.

No data was published. For the live PostgreSQL rehearsal, run bash integrations/pilot/demo.sh from the built checkout.",
        result["rows"], result["required_tests"], verdict(changed)?, changed["ledger_errors"],
        changed["net_cents"], changed["absolute_cents"], verdict(&result["corrected"])?,
    );
    Ok(())
}

fn learning_demo() -> Result<()> {
    let result = operations::invoke("learn", sketchy::demo::learning_request())?;
    println!(
        "140 synthetic days of orders · shadow only
Learned a {}-day cycle from {} days. Compared {} policies.",
        result["period"], result["training_ticks"], result["candidates"]["tested"]
    );
    if result["policy"].is_null() {
        println!("No policy recommended. Reasons: {}", result["blockers"]);
        return Ok(());
    }
    let policy: Policy = serde_json::from_value(result["policy"].clone())?;
    let holdout = &result["holdout"];
    println!(
        "Final {} days · Known failures detected {} · Missed {} · Other incidents opened {}",
        holdout["ticks"], holdout["matched"], holdout["missed"], holdout["unmatched_opens"]
    );
    for rule in &policy.rules {
        let (change, unit) = match rule.signal {
            sketchy::Signal::Shape => ("Share below $10 changes by", " percentage points"),
            sketchy::Signal::Nulls => ("Missing prices rise by", " percentage points"),
            sketchy::Signal::Volume => ("Order count changes by", "%"),
            _ => continue,
        };
        let limit = 100. * rule.threshold;
        if rule.phase_scale.is_empty() {
            println!("  {change} {limit:.3}{unit}");
        } else {
            let min = rule
                .phase_scale
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let max = rule.phase_scale.iter().copied().fold(0., f64::max);
            println!(
                "  {change} {:.3} to {:.3}{unit}, depending on the day",
                limit * min,
                limit * max
            );
        }
    }
    if policy.open_after == 1 {
        println!("Open an incident on the first breach.");
    } else {
        println!(
            "Open after {} consecutive breaches or one urgent breach.",
            policy.open_after
        );
    }
    println!("See --json for all synthetic trials and misses. No alerts sent or releases changed.");
    Ok(())
}

fn replay(policy: Policy) -> Result<()> {
    let mut monitor = Monitor::new(policy)?;
    let mut empty = true;
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let at_line = || format!("line {}", i + 1);
        let window: Window = serde_json::from_str(&line?).with_context(at_line)?;
        print_json(monitor.observe(window).with_context(at_line)?)?;
        empty = false;
    }
    ensure!(!empty, "no windows");
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let argv: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = argv.iter().map(String::as_str).collect();
    if matches!(
        args.as_slice(),
        [] | ["--help" | "-h"] | [_, "--help" | "-h"]
    ) {
        help(args.first().copied());
        return Ok(());
    }

    match args.as_slice() {
        ["gate", "snapshots", "--help" | "-h"] | ["snapshot", "diff", "--help" | "-h"] => {
            help(Some("snapshot"));
            Ok(())
        }
        ["--version" | "-V"] => {
            println!("sketchy {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        ["demo", "learn"] => learning_demo(),
        ["demo", "learn", "--request"] => print_json(sketchy::demo::learning_request()),
        ["demo", "learn", "--json"] => print_json(operations::invoke(
            "learn",
            sketchy::demo::learning_request(),
        )?),
        ["demo"] => demo(),
        ["demo", "--json"] => print_json(sketchy::demo::demo()?),
        ["mcp"] => server::mcp().await,
        ["serve"] => server::serve(7070).await,
        ["serve", port] => server::serve(port.parse()?).await,
        ["tools"] => print_json(
            operations::catalog()
                .into_iter()
                .map(tool_schema)
                .collect::<Vec<_>>(),
        ),
        ["tools", "--list"] => {
            for op in operations::catalog() {
                println!("{:<18} {}", op.name, op.description);
            }
            Ok(())
        }
        ["tools", name] => print_json(tool_schema(tool(name)?)),
        ["call", name] => print_json(invoke(tool(name)?.name)?),
        ["brief", options @ ..] if options.len() <= 1 => {
            let query = options
                .first()
                .map(|s| json_file(s))
                .transpose()?
                .unwrap_or_default();
            let release = serde_json::from_value(read_json(io::stdin().lock())?)?;
            print_json(sketchy::brief::Brief::new(&release)?.read(query)?)
        }
        ["snapshot"] => print_json(sketchy::snapshots::collect(io::stdin().lock())?),
        ["snapshot", "diff", source, copy] => print_json(sketchy::snapshots::diff(
            io::BufReader::new(File::open(source)?),
            io::BufReader::new(File::open(copy)?),
        )?),
        ["gate", "snapshots", path] => {
            let expected = read_json(File::open(path)?)?;
            let mut copies = read_json(io::stdin().lock())?;
            let fields = copies
                .as_object_mut()
                .context("expected a snapshot receipt object")?;
            ensure!(
                !fields.contains_key("expected"),
                "supply expected only from the publisher file"
            );
            fields.insert("expected".into(), expected);
            decision(operations::invoke("check_snapshots", copies)?)
        }
        ["gate", "snapshots"] => decision(invoke("check_snapshots")?),
        ["gate"] => decision(invoke("audit")?),
        ["gate", "release"] => decision(invoke("audit_release")?),
        ["gate", "recheck", path] => {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Publisher {
                current: sketchy::wap::Identity,
                audit_id: String,
            }
            let Publisher { current, audit_id } = json_file(path)?;
            decision(
                sketchy::wap::Recheck {
                    current,
                    audit_id,
                    audit: serde_json::from_value(read_json(io::stdin().lock())?)?,
                }
                .run()?,
            )
        }
        ["gate", "verify", path] => {
            let request = sketchy::wap::RecheckRelease {
                current: json_file(path)?,
                release: serde_json::from_value(read_json(io::stdin().lock())?)?,
            };
            decision(request.run()?)
        }
        #[cfg(feature = "history")]
        ["watch", "init", db, name] => print_json(sketchy::learn::watch::init(
            db.as_ref(),
            name,
            read_json(io::stdin().lock())?,
        )?),
        #[cfg(feature = "history")]
        ["watch", "ingest", db, name] => {
            let batch: sketchy::learn::watch::Frames =
                serde_json::from_value(read_json(io::stdin().lock())?)?;
            print_json(batch.ingest(db.as_ref(), name)?)
        }
        #[cfg(feature = "history")]
        ["watch", "append", db, name] => {
            let batch: sketchy::learn::watch::Batch =
                serde_json::from_value(read_json(io::stdin().lock())?)?;
            print_json(batch.append(db.as_ref(), name)?)
        }
        #[cfg(feature = "history")]
        ["watch", "read", db] => {
            let query: sketchy::learn::watch::Query =
                serde_json::from_value(read_json(io::stdin().lock())?)?;
            print_json(query.read(db.as_ref())?)
        }
        #[cfg(feature = "history")]
        ["journal", "record", db, name] => {
            let preview = serde_json::from_value(read_json(io::stdin().lock())?)?;
            print_json(sketchy::journal::record(db.as_ref(), name, preview)?)
        }
        #[cfg(feature = "history")]
        ["journal", "read", db] => {
            let query: sketchy::journal::Query =
                serde_json::from_value(read_json(io::stdin().lock())?)?;
            print_json(query.read(db.as_ref())?)
        }
        #[cfg(feature = "postgres")]
        ["pg-policy", path, rest @ ..] if rest.len() <= 1 => {
            let job: sketchy::pg::Job = json_file(path)?;
            let contract = rest.first().map(|p| json_file(p)).transpose()?;
            print_json(json!({"policy_digest":job.policy_digest(contract.as_ref())?}))
        }
        #[cfg(feature = "postgres")]
        ["pg-audit", path, rest @ ..] if matches!(rest.len(), 0 | 3) => {
            let job: sketchy::pg::Job = json_file(path)?;
            let review = if let [policy, target, code] = rest {
                Some(sketchy::dbt::load(
                    policy.as_ref(),
                    target.as_ref(),
                    code.parse()?,
                )?)
            } else {
                None
            };
            let dsn = std::env::var("SKETCHY_PG_DSN")
                .context("set SKETCHY_PG_DSN in the job environment")?;
            decision(job.run(&dsn, review).await?)
        }
        ["dbt-check", policy, target, code] => {
            let review = sketchy::dbt::load(policy.as_ref(), target.as_ref(), code.parse()?)?;
            decision(serde_json::to_value(review.run()?)?)
        }
        ["embedding-fit", options, file] => print_json(sketchy::embedding::fit_jsonl(
            io::BufReader::new(File::open(file)?),
            json_file(options)?,
        )?),
        ["embedding-profile", options] => print_json(sketchy::embedding::profile_jsonl(
            io::stdin().lock(),
            json_file(options)?,
        )?),
        ["learn-csv", series, tick, column, file, options @ ..] if options.len() <= 1 => {
            let options = options
                .first()
                .map(|p| json_file(p))
                .transpose()?
                .unwrap_or_else(|| json!({}));
            print_json(sketchy::learn::learn_csv(
                File::open(file)?,
                series,
                tick,
                column,
                options,
            )?)
        }
        ["describe", column, file] => print_json(sketchy::describe(File::open(file)?, column)?),
        ["profile", path, tick, file] => {
            let p = policy(path)?;
            let counts = p.layout.profile(File::open(file)?)?;
            print_json(operations::window(p, tick.parse()?, counts))
        }
        ["compare", path, base, current] => {
            let p = policy(path)?;
            let base = p.layout.profile(File::open(base)?)?;
            let now = p.layout.profile(File::open(current)?)?;
            print_json(compare(&p.layout, &base, 1, &now)?)
        }
        ["replay", path] => replay(policy(path)?),
        ["stream", path, partitions, ticks @ ..] if ticks.len() <= 1 => stream::run_checked(
            policy(path)?,
            partitions.parse()?,
            ticks.first().map(|s| s.parse()).transpose()?,
            io::stdin().lock(),
            io::stdout().lock(),
        ),
        _ => bail!(USAGE),
    }
}
