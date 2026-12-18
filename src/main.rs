use anyhow::{Context, Result, bail, ensure};
use sketchy::{Monitor, Policy, Window, compare, operations, server, stream};
use std::{
    fs::File,
    io::{self, BufRead, Write},
};
const USAGE: &str = "Sketchy checks a staged data release before publication.

Try sketchy demo for an offline example. Use sketchy tools --list for MCP operations.

sketchy demo [--json]
sketchy mcp | serve [PORT] | tools [--list | NAME] | call OPERATION < request.json
sketchy journal record DB NAME < observations.json
sketchy journal read DB < query.json
sketchy pg-policy JOB.json [POLICY.json]
sketchy pg-audit JOB.json [POLICY.json TARGET_DIR EXIT_CODE]
sketchy dbt-check POLICY.json TARGET_DIR EXIT_CODE
sketchy gate [release] < audit.json
sketchy describe COLUMN FILE.csv | profile POLICY TICK FILE.csv | compare POLICY BASE.csv CURRENT.csv
sketchy replay POLICY < windows.jsonl | stream POLICY PARTITIONS [EXPECTED_TICKS] < batches.jsonl";

fn help(command: Option<&str>) {
    println!("{USAGE}");
    let detail = match command {
        Some("gate") => {
            "Supply an audit on stdin. Use gate release for a multi-output request. Only a pass exits zero."
        }
        Some("dbt-check") => {
            "Read manifest.json and run_results.json in TARGET_DIR. Supply the build exit code and an independent test policy. Only a pass exits zero."
        }
        Some("pg-audit") => {
            "Use SKETCHY_PG_DSN for one read-only PostgreSQL transaction. Supply all three dbt arguments when required. Only a pass exits zero."
        }
        Some("journal") => {
            "Record observations from stdin or read a named schedule with a JSON query. These are proposed notifications only."
        }
        Some("serve") => "Bind the local unauthenticated HTTP API to 127.0.0.1. Default port 7070.",
        Some("call") => {
            "Use tools NAME to inspect an input schema. Success means execution completed. Check the verdict separately."
        }
        _ => {
            "The gate writes JSON to stdout and a decision summary to stderr. It never publishes or sends notifications."
        }
    };
    println!("\n{detail}");
}

fn decision(value: serde_json::Value) -> Result<()> {
    let verdict = value["verdict"].as_str().context("no audit verdict")?;
    let reason = ["violations", "holds", "warnings"]
        .into_iter()
        .flat_map(|key| value[key].as_array().into_iter().flatten())
        .filter_map(|v| v.as_str())
        .next();
    let action = match verdict {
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
fn arg(args: &[String], i: usize) -> Result<&str> {
    args.get(i).map(String::as_str).context(USAGE)
}
fn print_json(value: impl serde::Serialize) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &value)?;
    writeln!(out)?;
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() == 1
        || args
            .iter()
            .skip(1)
            .any(|a| matches!(a.as_str(), "--help" | "-h"))
    {
        help(args.get(1).map(String::as_str));
        return Ok(());
    }
    let cmd = arg(&args, 1)?;
    let len = args.len();
    match cmd {
        "--version" | "-V" if len == 2 => {
            println!("sketchy {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        "demo" if len == 2 || (len == 3 && args[2] == "--json") => {
            let result = sketchy::demo::demo()?;
            if len == 3 {
                return print_json(result);
            }
            let changed = &result["after_price_swap"];
            println!(
                "Orders release  ·  {} synthetic rows  ·  offline demo",
                result["rows"]
            );
            println!(
                "\n1. dbt passed {} required tests on the draft.",
                result["required_tests"]
            );
            println!(
                "2. Two prices swapped after the tests. The price histogram stayed identical."
            );
            println!(
                "3. {} — the ledger found {} wrong amounts. Keep the previous release visible.",
                changed["verdict"].as_str().unwrap().to_uppercase(),
                changed["ledger_errors"]
            );
            println!(
                "   Net change {} cents · sum of absolute differences {} cents.",
                changed["net_cents"], changed["absolute_cents"]
            );
            println!(
                "4. {} — after the correction, every amount reconciles.",
                result["corrected"]["verdict"]
                    .as_str()
                    .unwrap()
                    .to_uppercase()
            );
            println!(
                "\nNo data was published. For the live PostgreSQL rehearsal, run bash integrations/pilot/demo.sh from the built checkout."
            );
            return Ok(());
        }
        "tools" if len == 3 => {
            let tools = operations::catalog();
            if args[2] == "--list" {
                for op in tools {
                    println!("{:<18} {}", op.name, op.description);
                }
                return Ok(());
            }
            let tool = tools
                .into_iter()
                .find(|t| t.name == args[2])
                .context("unknown operation, use tools --list")?;
            return print_json(
                serde_json::json!({"name":tool.name,"description":tool.description,"inputSchema":tool.schema}),
            );
        }
        #[cfg(feature = "history")]
        "journal" if (len == 5 && args[2] == "record") || (len == 4 && args[2] == "read") => {
            let args_json =
                serde_json::from_reader::<_, sketchy::arguments::Arguments>(io::stdin().lock())?.0;
            let path = std::path::Path::new(&args[3]);
            let result = match args[2].as_str() {
                "record" if len == 5 => {
                    sketchy::journal::record(path, &args[4], serde_json::from_value(args_json)?)?
                }
                "read" if len == 4 => {
                    serde_json::from_value::<sketchy::journal::Query>(args_json)?.read(path)?
                }
                _ => bail!(USAGE),
            };
            return print_json(result);
        }
        #[cfg(feature = "postgres")]
        "pg-policy" if len == 3 || len == 4 => {
            let job: sketchy::pg::Job = serde_json::from_value(
                serde_json::from_reader::<_, sketchy::arguments::Arguments>(File::open(&args[2])?)?
                    .0,
            )?;
            let p = if len == 4 {
                Some(serde_json::from_value::<sketchy::dbt::Contract>(
                    serde_json::from_reader::<_, sketchy::arguments::Arguments>(File::open(
                        &args[3],
                    )?)?
                    .0,
                )?)
            } else {
                None
            };
            return print_json(serde_json::json!({"policy_digest":job.policy_digest(p.as_ref())?}));
        }
        #[cfg(feature = "postgres")]
        "pg-audit" if len == 3 || len == 6 => {
            let job: sketchy::pg::Job = serde_json::from_value(
                serde_json::from_reader::<_, sketchy::arguments::Arguments>(File::open(&args[2])?)?
                    .0,
            )?;
            let review = if len == 6 {
                Some(sketchy::dbt::load(
                    args[3].as_ref(),
                    args[4].as_ref(),
                    args[5].parse()?,
                )?)
            } else {
                None
            };
            let dsn = std::env::var("SKETCHY_PG_DSN")
                .context("set SKETCHY_PG_DSN in the job environment")?;
            let receipt = job.run(&dsn, review).await?;
            return decision(receipt);
        }
        "dbt-check" if len == 5 => {
            let report =
                sketchy::dbt::load(args[2].as_ref(), args[3].as_ref(), args[4].parse()?)?.run()?;
            return decision(serde_json::to_value(report)?);
        }
        "gate" if len == 2 || (len == 3 && args[2] == "release") => {
            let op = if len == 2 { "audit" } else { "audit_release" };
            let receipt = operations::invoke(
                op,
                serde_json::from_reader::<_, sketchy::arguments::Arguments>(io::stdin().lock())?.0,
            )?;
            return decision(receipt);
        }
        "mcp" if len == 2 => return server::mcp().await,
        "serve" if len == 2 || len == 3 => {
            let port = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(7070);
            return server::serve(port).await;
        }
        "tools" if len == 2 => {
            let tools = operations::catalog().into_iter().map(|o| {
                serde_json::json!({"name":o.name,"description":o.description,"inputSchema":o.schema})
            }).collect::<Vec<_>>();
            return print_json(tools);
        }
        "call" if len == 3 => {
            ensure!(
                operations::catalog().iter().any(|op| op.name == args[2]),
                "unknown operation, use tools --list"
            );
            let request =
                serde_json::from_reader::<_, sketchy::arguments::Arguments>(io::stdin().lock())?.0;
            return print_json(operations::invoke(&args[2], request)?);
        }
        "describe" if len == 4 => {
            return print_json(sketchy::describe(File::open(&args[3])?, &args[2])?);
        }
        "profile" | "compare" if len == 5 => (),
        "replay" if len == 3 => (),
        "stream" if len == 4 || len == 5 => (),
        _ => bail!(USAGE),
    }
    let policy: Policy = serde_json::from_reader(File::open(&args[2])?)?;
    policy.validate()?;
    match cmd {
        "profile" => {
            let counts = policy.layout.profile(File::open(&args[4])?)?;
            print_json(operations::window(policy, args[3].parse()?, counts))?;
        }
        "compare" => {
            let base = policy.layout.profile(File::open(&args[3])?)?;
            let now = policy.layout.profile(File::open(&args[4])?)?;
            print_json(compare(&policy.layout, &base, 1, &now)?)?;
        }
        "replay" => {
            let mut monitor = Monitor::new(policy)?;
            let mut empty = true;
            for (i, line) in io::stdin().lock().lines().enumerate() {
                let w: Window =
                    serde_json::from_str(&line?).with_context(|| format!("line {}", i + 1))?;
                print_json(
                    monitor
                        .observe(w)
                        .with_context(|| format!("line {}", i + 1))?,
                )?;
                empty = false;
            }
            ensure!(!empty, "no windows");
        }
        "stream" => stream::run_checked(
            policy,
            args[3].parse()?,
            args.get(4).map(|s| s.parse()).transpose()?,
            io::stdin().lock(),
            io::stdout().lock(),
        )?,
        _ => unreachable!(),
    }
    Ok(())
}
