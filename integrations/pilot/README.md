# Write, audit and publish a day of orders

Two prices swap after dbt passes. The total and histogram stay identical. Sketchy joins each order to a ledger and finds both errors. Readers keep yesterday’s version until the correction passes.

## Run the rehearsal

From the repository root, try the in-memory example with Rust alone.

```sh
cargo build --locked --release
target/release/sketchy demo
```

For real dbt builds against disposable PostgreSQL, continue with Bash, Docker, jq, OpenSSL and uv. The [demo](demo.sh) may download packages and an image. It uses synthetic data, temporary credentials and a loopback port.

```sh
out=$(mktemp -d)/builds
bash integrations/pilot/demo.sh "$out"
jq -c '{scenario,verdict,publication,visible}' "$out/publications.jsonl"
jq '.collection.differences' "$out/changed/receipt.json"
jq '.events' "$out/close-result.json" "$out/if-still-blocked.json"
```

| Draft | [dbt review](../dbt/README.md) | Live audit | Reader sees |
|---|---|---|---|
| Failed ledger test | Reject | Reject | Window 41 |
| Skipped test | Hold | Hold | Window 41 |
| Empty table | Hold | Reject | Window 41 |
| Swap after tests | Pass | Reject | Window 41 |
| Test hid two errors | Hold | Reject | Window 41 |
| Correction | Pass | Pass | Window 42 |

The swap shows `wrong_values: 2`, zero net change and 200 cents of absolute differences. The [journal](observe.sh) records one scheduled close across six attempts. The correction produces no events. If the swap persisted at close, the preview proposes one owner notice. Nothing is sent.

## Use the checks in a job

- Start with [orders.json](orders.json) and [review.sh](review.sh). The dbt target must be a permanent ordinary table with exactly three integer columns for key, value and window. The collector materializes an ordered digest, caps drafts at 100,000 rows and accepts up to 256 history windows.
- Require zero `duplicate_keys` and `unit_mismatches`. Missing, extra or ambiguous keys and unequal amounts count as violations. Without dbt, remove the `dbt_build` limit and run `sketchy pg-audit job.json`.
- Independently approve the policy from `sketchy pg-policy job.json required-tests.json`. A new dbt schema changes the digest. Keep the read-only `SKETCHY_PG_DSN` private and use verified TLS outside loopback.
- The rehearsal succeeds when expectations match. In a pipeline, capture each `pg-audit` exit status before formatting JSON. **Stop on any nonzero exit.** Only a separate [publisher](../postgres/README.md) can promote the sealed revision after rechecking the attempt, policy, digest and base generation.

## What if the ledger arrives late?

By default the job must establish readiness. For a separately refreshed ledger, add this field to the job before approving the policy.

```json
{"ledger_guard":{"manifest":"input.closes","version":2}}
```

The source owner must atomically maintain one closed record per ledger and tick with the approved version and expected row count. Each active ledger row needs the same `sketchy_version`. See [pressure.sh](pressure.sh) for the schema and edge cases.

Missing or conflicting evidence holds the draft unless another failure rejects it. Check `collection.ledger_status.reason` before trusting provisional differences. Query errors stop the audit. A matching version still requires an independent, trustworthy source.
