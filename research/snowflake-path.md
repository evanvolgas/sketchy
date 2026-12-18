# Should Sketchy become a Snowflake Native App?

**Start with a release audit in the customer's job.** Give the data owner one answer before they promote a private version, the evidence behind it, and the ability to replay the proposed policy against known failures. Use dbt to reach teams that already build staged models. Keep Snowflake execution available to teams with other orchestrators. Pursue an installable Native App once real deployments show that even aggregate results cannot leave the account or that local job deployment is blocking adoption.

The [Snowflake shadow example](../integrations/snowflake/README.md) demonstrates the workflow with a small Rust executable, one generated SELECT and a CSV of counts. It includes a sealed-input configuration for a customer pilot. It neither connects to an account nor authorizes publication.

## What an owner could try today

Imagine an orders fact table is about to replace yesterday's partition. Can it ship? Who should know if it cannot?

| Drill | Prices below $5 / $5 to under $100 / at least $100 | Independent evidence | Shadow decision |
|---|---|---|---|
| Approved draft | 7 / 2 / 1 | All ten keys and amounts match | Pass |
| Prices swapped between two orders | 7 / 2 / 1 | Two amount disagreements | Reject |
| No confirmation that the producer is done | 7 / 2 / 1 | Coverage unknown | Hold |

All three synthetic queries ran locally against DuckDB 1.5.5. Each generated query, including a fourth query referencing customer-specified tables, also parsed as one query with sqlparser 0.64.0 using its Snowflake dialect. The [tests](../integrations/snowflake/src/tests.rs) compare local output with the committed mock CSVs and execute the four-table plan against six scenarios on in-memory DuckDB tables. The root CLI's `audit` response agreed with the bridge's receipt in all three cases. **No live Snowflake test was performed.** These results establish the wiring on small synthetic inputs. They say nothing about warehouse latency, grants, CLI behavior, actual false alarms or deployment willingness.

In shadow mode the team records what would have happened. Keep the customer's actual publication process intact. For an enforced deployment the customer would need a trusted publisher that binds the exact scope, base generation, candidate and policy to the commit. A reject should be visible to the owner. An urgent interruption should account for the last serving version, reader impact and deadline. See [the alert example](alerts.md) and [warehouse publication risks](wap-warehouses.md).

## Where a Snowflake customer already has good options

Snowflake's [data quality notifications](https://docs.snowflake.com/en/user-guide/data-quality-notifications) cover both explicit expectations and anomalies relative to history on Enterprise Edition. Snowflake also supports [custom metrics over multiple table inputs](https://docs.snowflake.com/en/user-guide/data-quality-custom-dmfs). Its [referential integrity metric](https://docs.snowflake.com/en/sql-reference/functions/dmf_referential_integrity_count) checks compound keys and excludes null source keys. A customer could compare order IDs and amounts using those capabilities, with additional checks for nulls, duplicates and reverse coverage. A two-price swap is a useful demo of what a histogram misses. It is insufficient evidence that a separate product is necessary.

The commercial hypothesis is that owners struggle to **combine** required business checks, evidence of completeness, an interpretable distribution comparison and an exact release identity across providers. Ask for the last bad release, the checks that passed, what the owner did next and minutes of customer impact. Recreate it with their existing controls. Proceed only if the extra decision would have changed an outcome or saved measurable effort.

## How to deliver it

| Route | What it would take | When to choose it |
|---|---|---|
| Customer-operated Rust job | Generate a read-only query, run it with an existing restricted identity, return only approved summaries, store the receipt alongside the release. A runner must verify provenance and retention. | First pilot when policy permits local aggregate processing. The [example](../integrations/snowflake/README.md) covers the SQL and receipt portion. |
| dbt integration | Map selected staged outputs to the required release manifest. Require expected test results from this invocation and count omitted or stale evidence as unknown. Invoke the same Rust audit from a trusted job. | Teams already using dbt for staging. The [dbt artifact reference](https://docs.getdbt.com/reference/artifacts/run-results-json) explicitly limits results to executed nodes. Snowflake can also run a deployed project through [EXECUTE DBT PROJECT](https://docs.snowflake.com/en/sql-reference/sql/execute-dbt-project). Audit scheduling and publication remain separate integration work. |
| Snowpark Container Services job | Package the Rust worker in a customer-managed image. Arrange for read-only access to approved inputs and storage for results. A [job service](https://docs.snowflake.com/en/developer-guide/snowpark-container-services/tutorials/tutorial-2) runs with a compute pool and can use a separate query warehouse. | Pilot when audit summaries must remain in Snowflake. Measure startup, worker compute, warehouse work and failure recovery before making a distribution commitment. |
| Native App with containers | Package the in-account worker with installation, upgrade, roles and explicit [consumer object references](https://docs.snowflake.com/en/developer-guide/native-apps/requesting-refs). Account for [compute pool charges](https://docs.snowflake.com/en/developer-guide/native-apps/container-cost-governance) and [security review for distribution](https://docs.snowflake.com/en/developer-guide/native-apps/security-overview). | Repeated demand for governed installations. A [private listing](https://docs.snowflake.com/en/developer-guide/native-apps/native-apps-about) could support a small design-partner group before Marketplace distribution. No frontend is necessary for the proposed worker. |

[dbt Labs' WAP article](https://www.getdbt.com/blog/testing-is-not-enough-transforming-data-quality-with-write-audit-publish) makes the practical case for promoting the materialized data that passed. The rename sequence in an example needs platform-specific review. [Snowflake's transaction rules](https://docs.snowflake.com/en/sql-reference/transactions) give DDL its own transaction. A generation check, ledger insert and DDL swap cannot be assumed to commit together. [Snowflake's engineering article on Spark and Iceberg](https://www.snowflake.com/en/blog/spark-iceberg-write-audit-publish/) shows an alternative using an audit branch. That workflow relies on Iceberg capabilities and needs protection against a moved branch. See [the branch race experiment](wap-iceberg.md).

## What would change this recommendation?

1. **Deployment constraints.** If a willing customer cannot move even the counts outside Snowflake, try a single job service with a narrow reference set. If a private listing and repeatable installation solve the remaining blockers, test a Native App.
2. **Insufficient value.** Compare the proposed audit with existing native metrics and dbt tests on the same sealed drafts. Record violations unique to each, harmful passes, benign holds, stale minutes, interruptions per owner and time to a decision. Include quiet periods. Drop checks whose incremental value is lower than their scanning and triage cost.
3. **Unacceptable cost.** Capture actual query IDs and bytes scanned on a representative daily partition and during backfill. The SQL checks a dedicated candidate for out-of-scope rows and groups all keys for reconciliation. A compact output can still require expensive scans and joins. Use the [query history view](https://docs.snowflake.com/en/sql-reference/account-usage/query_history) with appropriate permissions. Measure warehouse costs separately from container charges.
4. **Insufficient assurance.** Exercise restricted roles, missing data, an incomplete ledger, late arrivals, an identical-count swap, and two publishers racing the same parent. If identity, closure, publisher exclusivity or recovery is unproven, keep the system in shadow mode.

Research reviewed December 17, 2026. The recommendation is a product hypothesis. No customer interviews, cloud benchmarks or billing observations informed it.
