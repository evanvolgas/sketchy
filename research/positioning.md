# Who would install Sketchy after a green dbt build?

**Proposed positioning** · Sketchy checks whether a staged data release is ready for readers. It verifies which dbt tests ran, compares the draft with an independent source, and gives the publisher a decision tied to the measured revision.

Start with an analytics engineer who owns a scheduled orders export, can keep a draft private, has an authoritative ledger, and must explain a delayed or incorrect release. The platform engineer who controls the publisher is the second person to involve. Without both, a successful demo could still leave the consumer reading an unchecked table.

Confidence is high that a green process can coexist with incomplete evidence in the demonstrated workflow. Confidence is low that teams will adopt a dedicated tool over well-maintained SQL and their orchestrator. No customers were interviewed and no competing product was benchmarked. The comparison below uses first-party material checked on December 17, 2026 and the local fixture.

## The cheapest alternative deserves a test

A skeptical engineer might check the exit code, require a list of successful tests, and disallow empty builds and custom failure counts. We tried that. The [dbt docs](https://docs.getdbt.com/reference/artifacts/run-results-json) say only executed nodes appear in the results. The [build command](https://docs.getdbt.com/reference/commands/build) allows schema-only runs, and [failure counting](https://docs.getdbt.com/reference/resource-configs/fail_calc) can use a custom expression. These are useful capabilities. The release owner decides which ones are appropriate for a particular obligation.

| Synthetic orders release | Exit 0 | Also require both successful tests | Also forbid empty mode and custom counts | Sketchy artifact review | Sketchy with PostgreSQL | Ledger disagreements |
|---|---|---|---|---|---|---:|
| Valid | Yes | Yes | Yes | Pass | Pass | 0 |
| Two prices swapped before testing | No | No | No | Reject | Reject | 2 |
| Required test excluded | Yes | No | No | Hold | Hold | 0 |
| Schema-only build | Yes | Yes | No | Hold | Reject | 1,000 |
| Failure calculation excludes the two wrong prices | Yes | Yes | No | Hold | Reject | 2 |
| Two prices swapped after testing | Yes | Yes | Yes | Pass | Reject | 2 |

On dbt Core 1.11.17 and PostgreSQL 17, the first five cases produce the same binary ship-or-stop decision with the strict script and the full audit. The [recorded artifact results](../integrations/dbt/results.jsonl) include the reasons. The excluded test is a policy hold on correct data. Counting it as a rescued business incident exaggerates effectiveness. The two price swaps illustrate a different point. The ledger test already caught the first one. In the last case, two prices changed after dbt produced accurate test results. The artifact review still passed, the histogram stayed identical, and checking the current draft found the disagreement.

**The advantage comes from when and against what the measurement runs.** The [demo harness](../integrations/dbt/demo.sh) also uses administrator SQL to check every expected discrepancy count. On these six cases, the strict script plus that post-seal join would make the same binary decisions. Sketchy has to earn its place through less maintenance across releases, reliable handling of stale approvals, or measurably faster diagnosis. If the team already has those properties, keep its existing process.

The [PostgreSQL guard](../integrations/postgres/guard.sql) separately illustrates how an authorized publisher can check the candidate identity, approval expiry and base generation before moving the reader pointer. The dbt exercise stops at a decision. A later change to the draft can still defeat any audit unless the publisher promotes the precise approved version. Neither the audit ID nor a digest authenticates the party that supplied it. The [dbt WAP article](https://www.getdbt.com/blog/testing-is-not-enough-transforming-data-quality-with-write-audit-publish) describes promoting the materialized output without recomputing it.

## What teams already have

| Existing choice | Established capability | Question for a prospective user |
|---|---|---|
| dbt | [Build](https://docs.getdbt.com/reference/commands/build) can skip downstream nodes after errors. [v2 checks](https://docs.getdbt.com/docs/build/checks?version=2) evaluate project metadata before warehouse work. [Advanced CI](https://docs.getdbt.com/docs/deploy/advanced-ci) compares pull-request and production data, and [audit_helper](https://github.com/dbt-labs/dbt-audit-helper) supplies comparison macros. | Who verifies a scheduled release when the code stays the same and the inputs change? |
| Datafold Classic | Its [dbt Core integration](https://docs.datafold.com/classic/integrations/orchestrators/dbt-core) uses manifests from main and pull requests for automated data diffs and can fail CI for key issues. | Can the existing diff cover this draft and its independent ledger at the moment of publication? |
| Elementary | The [dbt package](https://github.com/elementary-data/dbt-data-reliability) records artifacts and test results. [Table anomaly tests](https://github.com/elementary-data/dbt-data-reliability/blob/master/macros/edr/tests/test_table_anomalies.sql) already support seasonality, direction and sensitivity. | Would a better-configured existing test resolve the last incident? |
| Great Expectations | [Checkpoints and actions](https://docs.greatexpectations.io/docs/core/introduction/gx_overview/) run suites and process results. The [dbt tutorial](https://docs.greatexpectations.io/docs/reference/learn/integrations/dbt_tutorial/) combines PostgreSQL, dbt and Airflow. | Can the current checkpoint supply all required evidence to the publisher? |
| Soda | [Reconciliation checks](https://docs.soda.io/soda-documentation/developer-tools/contract-language-reference/reconciliation-checks) cover row and aggregate comparisons. The documentation specifies installation and licensing conditions for execution outside a runner. | If this is already installed, can we reuse its outcome and avoid scanning twice? |
| SQLMesh | [Blocking audits](https://sqlmesh.readthedocs.io/en/stable/concepts/audits/) on a plan can leave production untouched. During a scheduled run, failed audits can stop downstream processing after the production table changed. | Which execution path ships the recurring data that readers consume? |

These questions test the user's actual setup. The listed capabilities establish overlap. They cannot establish an absence of competitive features. Rust, MCP, histograms, and the phrase “shift left” are weak reasons on their own to change a working job.

## Where to enter and when to stop

Start with a [dbt Core job step](dbt-path.md) and the [PostgreSQL collector](../src/pg.rs). The [pilot](../integrations/pilot/demo.sh) keeps the consumer on its prior release. A team can evaluate artifact decisions without a database login. Independent reconciliation then requires access to approved relations, an owner for expected counts, immutable staging and a publishing protocol. The initial [pilot job](../integrations/pilot/orders.json) checks an integer order ID and price in cents. Its results apply to the covered fields. Additional columns need separate protection. Time all queries, especially the ledger join and digest. A [single-column scan](scan.md) cannot predict audit throughput.

Offer dbt macros when repeated setup dominates onboarding. Consider a [PostgreSQL extension](postgres-path.md) if source CPU dominates after query tuning and the operator can install it. Investigate [Snowflake-local execution](snowflake-path.md) if policy bars the export of aggregates. Seek repeated demand for managed installation before building a Native App. These are proposed decision criteria, with no evidence yet of willingness to pay.

### Interview before enabling enforcement

1. Ask the owner to walk through the last incorrect release and the last deliberately unusual release. Collect the exact timeline, last good revision, active tests, deadline and downstream outcome.
2. Ask the publisher operator to show how a retry, concurrent writer or late correction invalidates previous evidence. Find out whether they can hold a draft without taking the previous release offline.
3. Ask for a quiet period to review, the actual cost of investigation, and a named person willing to install and maintain the extra step. Ask who would approve that expense. Interest in a demo is weaker evidence than access to a specific pilot job.

### Compare on the same releases

Run in shadow mode with outbound messages disabled. Before looking at results, agree with the owner on a maximum delay, tolerated false holds and interruptions, and which errors are unacceptable. Compare the current workflow, the small script **plus an independent post-seal join**, and Sketchy. Freeze the policies, then evaluate a later period containing normal runs, planned promotions, retries and backfills. Track synthetic drills separately. Have an owner adjudicate every disagreement and a random sample of agreements, including quiet periods.

Report harmful passes per known harmful release, benign blocks per known healthy release, releases with unknown evidence, stale minutes, distinct proposed interruptions per owner, review time and total execution cost. Count repeated attempts against the same outage once for interruption burden and individually for compute. [The simulated promotion study](holds.md) illustrates the cost of treating surprising data as broken. [The routing exercise](alerts.md) distinguishes a rejected private draft from reader impact.

Proceed only if the team demonstrates a prevented harmful release or measurable operational savings against that stronger baseline within its agreed budgets. Stop if a smaller script does the same job, staging cannot be isolated, or the ledger shares the same unverified failure source. If real failures are too rare for comparison, report uncertainty and continue observation.

## Reproduce the comparison

Use Bash and the prerequisites from the [dbt rehearsal](../integrations/dbt/README.md). The first three booleans below are the independent artifact baselines. The remaining columns come from the audit receipt. The short script assumes intact fixture files and trusted policy input. It intentionally omits version, invocation, relation and publication checks, so keep it out of a real release job.

```bash
set -euo pipefail
cargo build --locked --release
out=$(mktemp -d)/builds
bash integrations/pilot/demo.sh "$out"
for dir in "$out"/{valid,failed,omitted,empty,masked,changed}; do
  jq -r --arg name "${dir##*/}" --argjson exit_code "$(cat "$dir/exit_code")" \
    --slurpfile policy "$dir/policy.json" --slurpfile manifest "$dir/manifest.json" \
    --slurpfile audit "$dir/receipt.json" '
    . as $r | $policy[0] as $p | $manifest[0] as $m |
    ($exit_code == 0) as $green |
    ($green and all($p.tests[]; . as $id |
       [$r.results[] | select(.unique_id == $id) | [.status, .failures]]
        == [["pass", 0]])) as $required |
    ($required and $r.args.empty == false and
       all($p.tests[]; $m.nodes[.].config.fail_calc == "count(*)")) as $strict |
    [$name, $green, $required, $strict, $audit[0].collection.dbt.verdict,
      $audit[0].verdict, $audit[0].collection.checks.unit_mismatches] | @tsv
  ' "$dir/run_results.json"
done
```
