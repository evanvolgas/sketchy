# Did dbt run the required tests?

A successful build can skip a test. Sketchy compares the tests you required with the results dbt actually recorded. This example leaves the published table untouched.

## Run six synthetic builds

From the repository root, use Rust, Bash, Docker, jq, OpenSSL and uv. The [demo](demo.sh) starts disposable PostgreSQL on loopback and may download the image, Python and pinned dbt packages.

```sh
cargo build --locked
work=$(mktemp -d)
SKETCHY_BIN="$PWD/target/debug/sketchy" SKETCHY_DEMO_PRESSURE=1 \
  bash integrations/dbt/demo.sh "$work/builds"
```

| Build | dbt exit | Artifact verdict | What happened |
|---|---:|---|---|
| `valid` | 0 | Pass | All required tests passed |
| `failed` | 1 | Reject | The ledger test caught two swapped prices |
| `omitted` | 0 | Hold | The ledger test never ran |
| `empty` | 0 | Hold | `--empty` restricted the input |
| `changed` | 0 | Pass | Prices changed **after** testing |
| `masked` | 0 | Hold | A custom failure count excluded affected orders |

The script succeeds when all expected verdicts match. Omit `SKETCHY_DEMO_PRESSURE` for the first three cases or `SKETCHY_BIN` to generate artifacts alone.

## Inspect the skipped test

```sh
d="$work/builds/omitted"
jq '.nodes["test.sketchy_demo.ledger_matches"].unique_id' "$d/manifest.json"
jq '.results[].unique_id' "$d/run_results.json"
target/debug/sketchy dbt-check "$d/policy.json" "$d" "$(cat "$d/exit_code")"
```

The manifest lists `ledger_matches`. The results omit it. Expect a JSON hold and a nonzero exit. **Stop the release on any nonzero exit.** A pass covers only the build evidence. The [combined pilot](../pilot/README.md) catches the later swap by reading the draft.

The reviewer supports PostgreSQL table models with dbt manifest v12 and run results v6. For real builds, approve the model, relation, tests and optional SQL pins independently. Capture the invocation ID and exit status in the trusted job. An ID correlates files without authenticating them. Keep artifacts private because they may contain SQL and secrets.

For a custom check, set `SKETCHY_DBT_POSTCHECK` to an absolute trusted executable path. It receives `SKETCHY_DBT_DIR`, `SKETCHY_DBT_SCENARIO`, `SKETCHY_DBT_SCHEMA` and a temporary read-only `SKETCHY_PG_DSN`. Never log the DSN. Return zero only when the scenario matches expectations.
