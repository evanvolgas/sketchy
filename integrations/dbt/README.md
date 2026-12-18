# A dbt release rehearsal with Sketchy

Reproduce a failed build and a successful build that quietly skipped a required test. A PostgreSQL consumer sees the earlier release throughout. All examples use synthetic data. This standalone example leaves the original table untouched. The combined pilot additionally promotes the corrected version through an isolated guard.

For combined artifact and live PostgreSQL decisions, try the [pilot](../pilot/demo.sh). The instructions below isolate the artifact review so you can see what it establishes by itself.

## Run locally

Use Docker, Bash, jq, OpenSSL, uv and the workspace's Rust toolchain. Run from the repository root. The output path must be new. The first run may download the pinned PostgreSQL image, Python 3.12 and dbt into local caches.

```sh
cargo build --locked
work=$(mktemp -d)
SKETCHY_BIN="$PWD/target/debug/sketchy" SKETCHY_DEMO_PRESSURE=1 \
  bash integrations/dbt/demo.sh "$work/builds"
```

The [script](demo.sh) uses a disposable PostgreSQL 17 container, a random loopback port and temporary credentials. Each build uses a dedicated schema. dbt Core 1.11.17 and dbt-postgres 1.11.0 run in uv's isolated environment. The SQL models, dbt tests and profile live inside this directory. Sketchy's decision engine runs in Rust. No global dbt installation or external account is necessary.

| Directory | Change to window 42 | dbt exit | Expected Sketchy verdict |
|---|---|---:|---|
| `valid` | All 1,000 order IDs and amounts match the ledger | 0 | Pass |
| `failed` | Two order prices swap places while the price distribution stays identical | 1 | Reject with two ledger mismatches |
| `omitted` | Exclude the required ledger test | 0 | Hold for a missing result |
| `empty` | Schema-only build with `--empty` | 0 | Hold because the input was restricted |
| `changed` | Two prices change after the tests completed | 0 | Artifact pass. The combined pilot rejects the measured draft. |
| `masked` | Two swapped prices, but the test's custom metric excludes IDs 1 to 10 | 0 | Hold because the metric cannot certify a violation count |

The last three scenarios run only with `SKETCHY_DEMO_PRESSURE=1`. A nonzero Sketchy exit and a printed diagnostic are expected for each hold and rejection. The **test harness** succeeds when all expected outcomes occur. In a pipeline, use the **individual gate's** exit code. Supplying no `SKETCHY_BIN` generates the artifacts without running the Rust checks.

## Inspect one decision

```sh
d="$work/builds/omitted"
jq '.nodes["test.sketchy_demo.ledger_matches"].depends_on.nodes' "$d/manifest.json"
jq '.results[] | {unique_id, status, failures}' "$d/run_results.json"
target/debug/sketchy dbt-check "$d/policy.json" "$d" "$(cat "$d/exit_code")"
```

The test appears in the manifest. It is missing from the completed results. The Rust command writes its report to stdout and exits nonzero. Rerun all fixture assertions without starting a new database with `bash integrations/dbt/check.sh "$PWD/target/debug/sketchy" "$work/builds"`. The checker writes one JSON object per scenario to stdout. [Recorded outputs](results.jsonl) show the expected shape.

The fixture writes each invocation to a fresh directory including JSON events on stdout, the dbt process exit code and both artifacts. It assembles `policy.json` from explicit model and test IDs, expected database and schema, and the invocation ID recorded in events. Keep real policies, logs and expected deployment identity in a trusted orchestration system. Treat dbt artifact directories as sensitive because they include SQL, arguments and paths. A matching invocation ID establishes correlation only.

## Verify the database too

The [bootstrap](bootstrap.sql) creates a ledger, two known history windows and a consumer table at window 41. The builder reads the input and writes a draft. After dbt exits the administrator takes ownership, checks for actual ledger mismatches, validates access, and verifies that the consumer still sees 1,000 rows at window 41. Both source tables share a generator here. Real audits need a trusted independent reference.

To exercise a second read-only check, set `SKETCHY_DBT_POSTCHECK` to an absolute path to your trusted executable. It runs once per scenario from the directory in which the demo was launched. The callback receives these variables.

| Environment variable | Meaning |
|---|---|
| `SKETCHY_PG_DSN` | Local ephemeral auditor connection. Keep it out of logs and command lines. |
| `SKETCHY_DBT_DIR` | Absolute artifact directory for this build |
| `SKETCHY_DBT_SCENARIO` | Scenario from the table above |
| `SKETCHY_DBT_SCHEMA` | Draft schema containing `orders` |

The auditor can read the candidate, `input.price_ledger` and `input.history`. Each relation has integer columns `order_id`, `window_id` and `price_cents`. History includes 1,000 rows for each of windows 40 and 41. The ledger contains 1,000 rows for window 42. The callback must return zero on the expected **test outcome**, including an expected blocked release. A nonzero callback aborts the demo. PostgreSQL is removed when the script exits.

The post-build ownership transfer assumes an isolated trusted dbt process with no intervening writers. Production must prevent changes between measurement and sealing, pin the measured content and revalidate it at publication. See [product positioning and implementation limits](../../research/dbt-path.md) and [the publication integration](../../research/publication.md).
