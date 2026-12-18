# Where Sketchy fits in a dbt release

**Product hypothesis.** A team that already runs dbt tests would install a small Rust command in its release job if it could answer “What evidence is missing before these readers can trust this release?” The first users to interview are analytics engineers responsible for a consequential table with a publication deadline, such as invoicing. They already own a model, tests and a recovery path. An early sign of value would be an owner identifying a publish they would have stopped or an interruption they would have avoided. Adoption and willingness to pay remain untested.

## A workflow the team can try

Run the [dbt and PostgreSQL rehearsal](../integrations/dbt/README.md) with a disposable PostgreSQL 17 database. Keep the consumer on window 41. Write each candidate for window 42 to its own schema. The candidate can be inspected even when a test failed. Compare artifact evidence, then have an independent read-only collector check actual counts and prices on the sealed candidate. A publisher needs the same verified content and a current authorization at commit. The rehearsal never promotes anything.

The [dbt WAP article](https://www.getdbt.com/blog/testing-is-not-enough-transforming-data-quality-with-write-audit-publish) gives a useful test for this design. Rerunning a successful transformation during promotion would leave the final output unaudited. [Dagster’s workflow discussion](https://dagster.io/blog/python-write-audit-publish) places staging, validation and release under orchestration. The Rust tool can return evidence in either workflow. It does not own the warehouse, production credentials or the authority to publish.

| Distribution option | What the operator installs | Strength | Limitation |
|---|---|---|---|
| **Rust command after dbt Core** | One binary and a reviewed policy in the existing job runner | Locally verifies which prescribed checks actually ran and can stop the next step | Requires a private write target, a trusted job and a separately controlled publisher |
| Optional dbt package | Versioned macros or data tests via [dbt packages](https://docs.getdbt.com/docs/build/packages) | Standardizes how a project emits evidence across multiple models | A package executes within project configuration. A release contract held only there can change with the model under test |
| dbt platform integration | A customer-managed receiver and job coordinator | Reuses hosted scheduling and run artifacts | A post-run event cannot undo writes to a consumer-visible schema. Requires an authenticated job-to-release mapping. Cloud execution is untested |
| Database-specific component | A collector or guarded publisher for that engine | Access to the actual candidate and the database's locking or snapshot semantics | Cannot establish which tests dbt omitted from its command. Installation and operational details vary by backend |

Start with the first path alongside a PostgreSQL read-only collector. Offer package macros when repeated setup costs justify them. Reassess a hosted integration after measuring the number of customers that can already run a binary next to dbt. An owner can investigate the result over MCP. The pipeline should enforce the result even when no agent is running.

## A successful process can still lack evidence

The [dbt build command](https://docs.getdbt.com/reference/commands/build) creates a [manifest](https://docs.getdbt.com/reference/artifacts/manifest-json) and [run results](https://docs.getdbt.com/reference/artifacts/run-results-json). The manifest includes resources outside the selected subset. Run results show what actually ran. Require the planned IDs from a trusted policy, then match both files to the command's [invocation ID](https://docs.getdbt.com/reference/dbt-jinja-functions/invocation_id) recorded in structured events. A fresh artifact directory prevents a failed invocation from leaving the previous command's usable files in place. Check the actual [process exit](https://docs.getdbt.com/reference/exit-codes) even if both files exist.

The [fixture](../integrations/dbt/demo.sh) uses dbt Core 1.11.17, dbt-postgres 1.11.0, manifest v12 and run-results v6 on PostgreSQL. Its contract requires a single table, an exact relation, and two direct singular tests. The following outcomes concern one fixture, with each build isolated in its own draft schema.

| Case | What dbt saw | What a separate database check saw | Artifact decision |
|---|---|---|---|
| Valid | Both tests passed | 1,000 candidate rows and 0 ledger discrepancies | Pass |
| Price swap | Ledger test failed with two failures | Two orders disagreed although the price histogram was unchanged | Reject |
| Omitted | Exit zero, one successful test, second still in manifest | Correct data, no evidence of the required ledger test running | Hold |
| Empty | Exit zero, both tests passed | Zero rows compared with 1,000 expected | Hold |
| Custom failure count | Exit zero, both tests passed | Two wrong prices hidden by a metric excluding IDs 1 through 10 | Hold |

[Recorded CLI responses](../integrations/dbt/results.jsonl) give the artifact verdicts and reasons. In the failed and custom-metric runs, the model and test `compiled_code` strings from run results agreed byte for byte after substituting the unique schema names. The custom case changed `fail_calc` to `count(*) filter (where order_id > 10)`. The resulting dbt wrapper excluded both wrong orders. In the [combined pilot](../integrations/pilot/demo.sh), an independent SQL check can turn an artifact hold into a rejection by verifying the actual prices.

The last three cases are different. A coverage gap, a schema-only dry run and a different definition of failure require different remedies. A hold requests missing evidence. An adjudicated data fault warrants a rejection. These are decisions about this private draft. Track the age of the last verified publication before escalating to a person. A broken build can remain private long enough for a correction.

In particular, [`--empty`](https://docs.getdbt.com/reference/commands/build#the---empty-flag) restricts references and sources, including the ledger in this project. The [failure calculation](https://docs.getdbt.com/reference/resource-configs/fail_calc), [row limit](https://docs.getdbt.com/reference/resource-configs/limit) and [severity settings](https://docs.getdbt.com/reference/resource-configs/severity) can also change what gets reported. Inspecting the compiled inner SQL alone misses configuration that wraps it during execution. A zero count means little until the collector can show the right population was tested.

## What the CLI can establish

The [Rust implementation](../src/dbt.rs) validates required identifiers, command and metadata compatibility, the model relation, direct test dependencies, compiled SQL consistency, the configured check semantics it supports, and required statuses and failure counts. Its optional SHA-256 pins cover all required compiled statements. Derive pins from an independently approved build for the exact target. Changing a draft schema can change rendered SQL and therefore the digest. Do not automatically enroll the hashes of an unreviewed candidate.

An invocation ID, a digest and a zero count cannot authenticate an untrusted producer. Macros, test SQL, materializations, view definitions, hooks, permissions or the warehouse itself can change outside what those fields certify. Even a passing table can be modified after the tests. A production contract should approve the project commit, dependencies, invocation, target and generated checks separately. Prevent writes during the evidence interval, measure the actual candidate against the expected input manifest, and record a content-bound [publication receipt](publication.md). Keep historical baselines outside the draft's write permissions.

## Hosted dbt proposal

1. Configure a **draft-only deployment job**. A [dbt CI schema](https://docs.getdbt.com/docs/deploy/continuous-integration) is useful for validating a pull request. A later deployment can build different data. Audit the actual proposed deployment.
2. Have an authenticated coordinator receive [`job.run.completed`](https://docs.getdbt.com/docs/deploy/webhooks). That event includes failed runs and follows artifact ingestion. An earlier error webhook may arrive before artifacts are available. Validate the signature on the raw body, reject unexpected contexts, reconcile missed events and deduplicate delivery.
3. Use the [Administrative API](https://docs.getdbt.com/docs/dbt-apis/admin-api) to fetch the relevant [artifacts](https://docs.getdbt.com/docs/deploy/artifacts) for the specific run and build step. Pin account, environment, job, commit, attempt, candidate and command identity. Prefer one build command per release while validating the mapping. Never substitute the newest successful run. If the exact command status, invocation or candidate identity cannot be established, keep the decision advisory.
4. Evaluate through the same Rust engine on a trusted worker. Store evidence privately. Expose redacted decisions to a caller. A separate guarded action can promote after all checks pass. Never point a public webhook at Sketchy's loopback HTTP server.

No cloud account, Snowflake deployment, dbt v2 execution or hosted release was tested here. Verify artifact compatibility, plan entitlements, principal scope, selection and retry behavior before offering these paths.
