# First run review

December 17, 2026 · Local review of the 0.1.0 debug binary at 19:57 UTC

**Start with the moment an engineer has to decide whether to publish.** The [two-table example](../examples/wap/release.json) has a compelling answer. The orders and payments checks each pass. Three payments have no matching order, so the full release must stop. The most useful first screen would show the overall decision, the specific failed check and the next safe step.

This review records a development snapshot. The [README](../README.md), [CLI](../src/main.rs) and [API](api.md) can change after these observations. I used the local prebuilt binary, supplied fixtures, standard I/O MCP and existing synthetic dbt outputs. I did not measure installation from a cold cache, connect to a live database or run any remote jobs.

## One release, three different success signals

The following probes all used the same [fixture](../examples/wap/release.json).

| Entry point | Process or protocol outcome | Release verdict |
|---|---|---|
| `sketchy gate release` | Exit 1, JSON on stdout and a blocking message on stderr | Reject |
| `sketchy call audit_release` | Exit 0, identical JSON on stdout | Reject |
| MCP `audit_release` | `isError=false` | Reject in `structuredContent.verdict` |

The rejected response contained 3,778 characters. The two nested passes started at zero-based offsets 1,802 and 3,566. The top-level rejection first appeared at 3,695. A person scanning the first occurrence of “verdict” can easily make the wrong decision. On my local shell, piping the rejected command to a successful `jq` returned exit 0 by default, and 1 with `pipefail` enabled. A gate should retain its own status even when formatting changes.

### Inspect the top-level result

In Bash or zsh with `jq` available, run from the checkout after `cargo build --locked`. The second line intentionally exits nonzero.

```sh
set -o pipefail
target/debug/sketchy gate release < examples/wap/release.json |
  jq '{verdict,violations,holds,outputs:(.receipts|map_values(.verdict))}'
```

For job integration, capture the command's status directly. Require a successful execution and a valid top-level pass. Missing output, a timeout, failed parsing or missing coverage must leave publication blocked. Even a passing audit requires a separate [publisher guard](../integrations/postgres/README.md). Never parse the human explanation for control flow.

## First-run observations

| Probe | Observed | Improvement to test |
|---|---|---|
| [Single audit](../examples/wap/audit.json) | Pass with a warning, 1,852 characters of compact output. The price share fell from 76% to 60%. | Show “Pass with warning” and the direction, cut and units alongside machine-readable data. |
| Remove the duplicate-key check | Hold, exit 1. Setting its count to two gives reject, also exit 1. Removing the entire checks object gives exit 1 and no receipt. | Distinguish “wait for evidence”, “correct the draft” and “fix the request” in documentation and diagnostics. |
| [Resolution](../examples/shape.json) | Unresolved range 400–500 cents, then a seven-point change after recount. | Explain which decision needs more evidence and the cost of a second query. |
| [Alert preview](../examples/alerts.json) | Owner at tick 2, page at 4, resolve at 6. One episode starting at tick 2. | Show this timeline next to the blocked release, with delivery explicitly disabled. |
| [Four-window stream](../examples/stream.jsonl) | Training, review, opened incident, incomplete. The last tick retained the incident. | Show the active state next to the missing coverage to prevent a false recovery assumption. |
| `--version`, `gate --help`, `dbt-check --help` | Exit 1 and generic usage. `serve --help` tried to parse a port. `call --help` tried to parse stdin. | Handle version and per-command help before opening a file or reading stdin. |
| `tools` | 47,037 characters and 17 schemas. MCP discovery returned the same 17 names on this host. | Provide a compact list and a command to inspect a single schema. Discover the configured catalog at runtime. |
| [dbt scenarios](../integrations/dbt/README.md) | Replaying the changed draft's artifact check passed. The [combined pilot](../integrations/pilot/demo.sh) receipt rejected two mismatches. | Give the example a prominent place in the quickstart. A green test run can predate the final staged data. |

The four CLI fixture calls completed in roughly 10–20 ms each on this machine after compilation. Those single observations measure neither throughput nor deployment time. The pilot requires Docker, dbt and additional setup. A new user should see the core decision without provisioning any of those.

## Suggested packaging and acceptance checks

1. **Give the installed binary a self-contained example.** Include a synthetic release and run the real dispatcher in a demo command. Preserve existing JSON for automations. Tests should invoke the binary from a directory without an `examples/` tree and check that no credentials, database or network are required.
2. **Offer a short CLI inventory.** Prefer examples and output interpretation to a wall of schemas. Help should indicate whether PostgreSQL collection and local history were compiled in. Verify a minimal Cargo build and the default build separately. The [Cargo manifest](../Cargo.toml) includes optional database features and has publication disabled.
3. **Make the environment boundary explicit.** Point from the quickstart to the combined dbt pilot, the optional PostgreSQL publication demo and the local journal. Explain that a local MCP server can inspect materialized evidence when configured. The operator supplies database access to the job. A tool caller cannot choose those credentials.
4. **Check comprehension with an engineer unfamiliar with the implementation.** Starting from a fresh checkout, record time to the first interpreted verdict, whether they correctly withhold the rejected release, whether they can locate the specific failed relationship, and whether they know who receives an alert. Record dependency installation separately. No customer usability claims follow from this single developer walkthrough.
