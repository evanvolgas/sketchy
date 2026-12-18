# Write, audit and publish with Iceberg

**Approve one immutable candidate against one exact published base.** The branch is where a job works. Its name alone cannot identify the audited data. Sketchy generates a pinned [Trino SQL plan](sql.md) and validates the counts returned by a separate executor. The [Rust integration test](../tests/sql.rs) reads a pinned snapshot after an intervening delete. The catalog publication protocol below is a proposal for an external publisher. A successful Sketchy result does not move any catalog pointer.

## The stale-head experiment

The Iceberg [Spark procedure](https://iceberg.apache.org/docs/latest/spark-procedures/#fast_forward) accepts table and branch names. Its [implementation in Iceberg 1.9.2](https://github.com/apache/iceberg/blob/apache-iceberg-1.9.2/spark/v3.5/spark/src/main/java/org/apache/iceberg/spark/procedures/FastForwardBranchProcedure.java#L30-L78) has no parameters for the expected base or audited snapshot. The following is deliberately unsafe test SQL for a **disposable, empty local catalog**. The second insert models a late retry touching the staging branch after the audit.

```sql
CREATE NAMESPACE IF NOT EXISTS warehouse.lab;
CREATE TABLE warehouse.lab.orders (id BIGINT, price BIGINT) USING iceberg TBLPROPERTIES ('write.wap.enabled'='true');
INSERT INTO warehouse.lab.orders VALUES (1, 4);
ALTER TABLE warehouse.lab.orders CREATE BRANCH audit_run17 RETAIN 7 DAYS;
INSERT INTO warehouse.lab.orders.branch_audit_run17 VALUES (2, 8);
SELECT 'before', name, snapshot_id FROM warehouse.lab.orders.refs ORDER BY name;
SELECT 'audit', count(*), sum(price) FROM warehouse.lab.orders.branch_audit_run17;
SELECT 'production', count(*), sum(price) FROM warehouse.lab.orders;
INSERT INTO warehouse.lab.orders.branch_audit_run17 VALUES (3, 8000);
SELECT 'after', name, snapshot_id FROM warehouse.lab.orders.refs ORDER BY name;
CALL warehouse.system.fast_forward('lab.orders','main','audit_run17');
SELECT 'production promoted', count(*), sum(price) FROM warehouse.lab.orders;
ALTER TABLE warehouse.lab.orders DROP BRANCH audit_run17;
```

I ran the script twice using isolated Spark 3.5.5 containers with the [Iceberg 1.9.2 Spark 3.5 runtime](https://repo.maven.apache.org/maven2/org/apache/iceberg/iceberg-spark-runtime-3.5_2.12/1.9.2/) and a local Hadoop catalog. Both runs produced the same counts and sums. The first run logged a hostname warning while disconnected from the network. Repeating with the container hostname set to localhost gave the same result.

| State | Rows | Sum of price | Snapshot from second run |
|---|---:|---:|---|
| Main during audit | 1 | 4 | `6179972522562297818` |
| Audited branch | 2 | 12 | `5937397156382934666` |
| Main after late branch insert and fast-forward | 3 | 8,012 | `3815260977269321355` |

**Main had stayed still throughout the audit and fast-forward succeeded.** Even a perfectly accurate audit of the two rows could not detect the third, later row. Reproduce by saving the SQL as `demo.sql` and the runtime as `runtime.jar` in an empty directory.

```sh
docker run --rm --network none --hostname localhost --cpus 2 --memory=2400m \
  -e SPARK_LOCAL_IP=127.0.0.1 -w /tmp \
  -v "$PWD/runtime.jar:/opt/spark/jars/iceberg-spark-runtime.jar:ro" \
  -v "$PWD/demo.sql:/tmp/demo.sql:ro" \
  --entrypoint /opt/spark/bin/spark-sql apache/spark:3.5.5 \
  --master 'local[2]' --driver-memory 1g --conf spark.ui.enabled=false \
  --conf spark.sql.shuffle.partitions=2 \
  --conf spark.sql.extensions=org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions \
  --conf spark.sql.catalog.warehouse=org.apache.iceberg.spark.SparkCatalog \
  --conf spark.sql.catalog.warehouse.type=hadoop \
  --conf spark.sql.catalog.warehouse.warehouse=file:/tmp/data -S -f /tmp/demo.sql
```

## Proposed publication protocol for a single table

1. **Record the start.** In the publishing job, resolve the catalog, namespace, table UUID, schema, partition spec, current `main` snapshot B and the exact input manifest. Verify the intended scope. A first publication without a base is a separate bootstrap flow requiring positive contracts and an explicit release rule. A missing snapshot must never silently become a new table.
2. **Write in isolation.** Create a unique branch per attempt, rooted explicitly at B, for example `ALTER TABLE prod.sales.orders CREATE BRANCH audit_r17 AS OF VERSION 101 RETAIN 7 DAYS`. Prefer Spark's explicit `prod.sales.orders.branch_audit_r17` write target. Reserve this ref for one writer. Set retention above the longest audit and investigation interval. [Spark DDL](https://iceberg.apache.org/docs/latest/spark-ddl/#alter-table-create-branch) and [branch writes](https://iceberg.apache.org/docs/latest/spark-writes/#writing-to-branches) describe the syntax. Branches isolate snapshot histories. [The table schema is shared across branches](https://iceberg.apache.org/docs/latest/branching/), so isolate incompatible schema migrations separately. Restrict staging visibility through catalog and storage permissions.
3. **Seal the output.** Resolve candidate snapshot C after all tasks and cleanup writes. Require that the writer has stopped. Confirm the table identity, that main still references B, that C descends from B and that every intervening change belongs to this run. Check the full affected partition set, including deletions. For a single-commit attempt require `parent(C) = B`. Use [Trino refs and snapshots](https://trino.io/docs/current/connector/iceberg.html#refs-table) for inspection. The authoritative final check belongs at commit.
4. **Audit the candidate the reader would see.** Run the [Trino time-travel query](https://trino.io/docs/current/connector/iceberg.html#time-travel-queries) for C and, where comparable, B. Give the Rust planner `"snapshot_id":"102"` for C and `"snapshot_id":"101"` for B, for example. Check the new batch against its independent source manifest, the resulting table against invariants and comparable historical windows against accepted profiles. For append-only new dates, the same tick at B may legitimately have zero rows. Compare that tick against the expected delivery and analogous earlier ticks. Checking only the whole table can hide a corrupt small load. Retain query IDs, scope, coverage, policy version, evidence digest, decision, expiry, and both snapshot IDs. A rejected candidate never trains the baseline.
5. **Publish conditionally.** Only the trusted orchestrator can attempt promotion. It checks that the recorded decision permits release under the current policy and verifies the evidence receipt. Protect the target with an atomic compare-and-set. Conflict means the prior approval no longer applies. An earlier read of the two heads cannot guarantee they stay fixed. A successful read after promotion can detect an error too late to prevent exposure.
6. **Reconcile before retry.** Keep a durable run record. If the response is lost, check catalog history, the exact committed metadata and publisher records. A later writer may already have moved main beyond C. A different current head is insufficient proof of failure. Hold dispatch, retries, baseline admission and cleanup while outcome is unknown. Only after confirmed publication admit one accepted observation per scheduled tick. Send a single actionable notification according to a separate impact policy.

## Binding Sketchy's receipt to the Iceberg commit

The [Rust release checks](../src/wap.rs) require a stable identity. Use the catalog and table UUID in `dataset`, the precise audited slice in `scope`, B and C as decimal strings in `base_revision` and `candidate_revision`, and a monotone release counter for `base_generation`. The executor should compute `candidate_digest` from an immutable, versioned manifest of the files or content, logical scope, source inputs and schema. Preserve 64-bit snapshot IDs when constructing Iceberg REST JSON numbers. Keep contract approval and the authority to publish out of the tool caller's control.

A proposed publisher can use one [Iceberg REST table commit](https://github.com/apache/iceberg/blob/main/open-api/rest-catalog-open-api.yaml#L1108-L1207) containing [conditional requirements](https://github.com/apache/iceberg/blob/main/open-api/rest-catalog-open-api.yaml#L3547-L3677) and [reference updates](https://github.com/apache/iceberg/blob/main/open-api/rest-catalog-open-api.yaml#L3298-L3337). For example, suppose B is 101, C is 102 and the publisher owns a protected, preexisting generation tag `sk_gen_42` pointing to B. The publisher has already proved ancestry and scope. The example assumes default branch retention. Carry forward any customized retention parameters on main.

```json
{
  "identifier": {"namespace": ["sales"], "name": "orders"},
  "requirements": [
    {"type": "assert-table-uuid", "uuid": "70516087-491f-4981-9721-c3b4f40b8c74"},
    {"type": "assert-current-schema-id", "current-schema-id": 7},
    {"type": "assert-default-spec-id", "default-spec-id": 3},
    {"type": "assert-ref-snapshot-id", "ref": "main", "snapshot-id": 101},
    {"type": "assert-ref-snapshot-id", "ref": "audit_r17", "snapshot-id": 102},
    {"type": "assert-ref-snapshot-id", "ref": "sk_gen_42", "snapshot-id": 101},
    {"type": "assert-ref-snapshot-id", "ref": "sk_gen_43", "snapshot-id": null}
  ],
  "updates": [
    {"action": "set-snapshot-ref", "ref-name": "main", "type": "branch", "snapshot-id": 102},
    {"action": "remove-snapshot-ref", "ref-name": "sk_gen_42"},
    {"action": "set-snapshot-ref", "ref-name": "sk_gen_43", "type": "tag", "snapshot-id": 102}
  ]
}
```

**Why rotate a tag?** After a release and rollback, main can be B again. A stale receipt checking B alone could pass twice. Iceberg has no native assertion named `base_generation`. This scheme requires one protected generation tag per table, never reusing a tag name, and all main writers including maintenance and rollback rotating it in the same commit. Missing tag, multiple current tags, unsupported requirements, uncertainty about ancestry or a stale policy should halt publication. Governance must also prevent unauthorized alterations to immutable files and concurrent changes in policy or permissions that these requirements cannot express. Encountering a conflict means obtaining fresh evidence. A lost commit response means investigating the outcome before any retry.

### Conditional commit experiment

I exercised the request above against the [Apache Iceberg REST fixture](https://github.com/apache/iceberg/tree/main/docker/iceberg-rest-fixture) in a disposable local Docker network using the fixture's SQLite catalog. This was an external catalog experiment. The Rust server has no publication credentials. The two Spark runs above used only the local Hadoop catalog. The following results use the separate REST fixture.

| REST experiment, in order | HTTP result | Main and generation |
|---|---:|---|
| Assert C as the expected main snapshot instead of B | 409 | B, 42 |
| Assert B as the expected audit head instead of C | 409 | B, 42 |
| Assert C as the expected target of the generation tag | 409 | B, 42 |
| Send the original valid promotion | 200 | C, 43 |
| Guarded rollback, rotating 43 to 44 | 200 | B, 44 |
| Resend the original valid promotion unchanged | 409 | B, 44 |

The last failure reported that `sk_gen_42` was missing. The other two heads matched the old audit. This demonstrates the value of the generation check against a stale approval. It does not test concurrent writer load, access controls, lost responses or another catalog vendor's compatibility.

To reproduce the experiment on disposable infrastructure, use the following setup.

1. Start `apache/iceberg-rest-fixture@sha256:b54f139fb586664e4f096018179feda8443a151cf3573e6f60db97b390f75920` as `rest` on a private Docker network. Use `CATALOG_WAREHOUSE=file:/tmp/data` and `CATALOG_IO__IMPL=org.apache.iceberg.hadoop.HadoopFileIO`. Share an empty writable directory at `/tmp/data` with Spark. Wait for `GET /v1/config` on port 8181. Keep the test service private.
2. Use the same Spark image and runtime on that network, replacing the Hadoop-specific options with `spark.sql.catalog.warehouse.type=rest` and `spark.sql.catalog.warehouse.uri=http://rest:8181`. Remove the loopback and hostname overrides. Run the first four statements of the earlier SQL through creation of `audit_run17`, followed by the statements below in a fresh session. Read the actual UUID, schema ID, spec ID, B and C from `GET /v1/namespaces/lab/tables/orders`. Verify the new snapshot is on the branch before proceeding.

```sql
ALTER TABLE warehouse.lab.orders CREATE TAG sk_gen_42;
SET spark.wap.branch=audit_run17;
INSERT INTO warehouse.lab.orders VALUES (2, 8);
```

3. Send the JSON example to `POST /v1/namespaces/lab/tables/orders` with the corresponding substitutions, including namespace `lab` and branch `audit_run17`. Test each mistaken assertion independently before the first success. In the measured run B was `456445010167796570`, C was `1676954250685935845`, and schema and spec IDs were both 0. For the test rollback require main and tag 43 at C, tag 44 absent. Set main to B and rotate the tag to 44 at B in the same request. Retry the unchanged promotion. Destroy the test catalog when done.

**Compatibility finding.** The explicit `branch_audit_run17` insert worked on the Hadoop catalog. In the REST fixture, Spark's lookup included the escaped separator `lab%1Forders` and received HTTP 400 with “Suspicious Path Character”. The session-targeted branch succeeded on the opted-in table. Test branch routing against the exact runtime and catalog combination. Never silently retry a failed branch write against the ordinary table.

## Choosing a mechanism

| Mechanism | Appropriate use | Condition to check |
|---|---|---|
| Named Iceberg branch with Spark `fast_forward` | A single table under exclusive, enforceable writer coordination for both refs. | Recheck both heads inside that coordination. Refuse if either has moved. The [AWS Glue WAP walkthrough](https://aws.amazon.com/blogs/big-data/build-write-audit-publish-pattern-with-apache-iceberg-branching-and-aws-glue-data-quality/) filters data between staging and promotion. If cleaning changes the artifact, audit the cleaned output again and reconcile the rejected rows. |
| Session-scoped `spark.wap.branch` | Writers without explicit branch targeting. | Create the branch first and require `write.wap.enabled=true`. [SparkWriteConf](https://github.com/apache/iceberg/blob/apache-iceberg-1.9.2/spark/v3.5/spark/src/main/java/org/apache/iceberg/spark/SparkWriteConf.java#L427-L449) consults the session's WAP branch only when enabled. [This practitioner experiment](https://rangareddy.github.io/ApacheIcebergBranchingTagging/) shows an unintended main write otherwise. Use an isolated session and never combine branch ID, session branch and WAP ID. |
| Staged WAP ID and Spark `publish_changes` | Older workflows where the guarantee is about an approved change. | [The procedure](https://github.com/apache/iceberg/blob/apache-iceberg-1.9.2/spark/v3.5/spark/src/main/java/org/apache/iceberg/spark/procedures/PublishChangesProcedure.java#L77-L99) invokes cherry-pick. [Documented cherry-pick semantics](https://iceberg.apache.org/docs/latest/spark-procedures/#cherrypick_snapshot) can produce a different snapshot. An approved delta can interact with concurrent changes. Rebuild on the new parent and re-audit whenever the contract covers the final state. |
| Conditional Iceberg REST commit | A publisher enforcing exact refs, identity and generation in the same table update. | Verify actual catalog compatibility and authorization. Preserve current ref settings. A raw `set-snapshot-ref` needs an independent ancestry check. |
| Nessie catalog branch | Several related tables must become visible together. | Isolate the entire change set by Nessie commit hash and check the scope of all content changes. Table branches alone do not coordinate several distinct table commits. |

## A release involving several tables

A [Nessie commit](https://projectnessie.org/guides/about/) can group changes across content keys. In this proposed design, branch at the approved catalog commit H0, write all related datasets and resolve H1. Pin *every* audit read to H1, retain the mapping from content keys to table UUIDs and snapshot IDs, verify the entire H0→H1 change set, and run cross-table checks. A reader joining separate queries must likewise pin one catalog commit to avoid spanning publication.

Where allowed, use a conditional assignment from H0 to the already audited H1. Require descendant ancestry and a strict allowlist of all changed content. Preserve a monotone publication generation, including across rollbacks, for example by publishing a fresh revert commit with a new release record instead of moving the public ref back to an old hash. The [Nessie version store contract](https://github.com/projectnessie/nessie/blob/main/versioned/spi/src/main/java/org/projectnessie/versioned/VersionStore.java#L199-L241) distinguishes reference assignment with expected head from merging, which replays changes. A merge into a moving target may therefore require a fresh audit of the combined state. Test the installed catalog's actual permissions and compare-and-set behavior before enabling this path. No Nessie server was exercised here. If the only available mechanism is a series of independent table promotions, hold a release requiring all-or-nothing publication or use a shared versioned manifest through which all readers resolve their data.

## Cleanup and recovery

Drop only the attempt's branch after confirming the publication outcome and retaining any required forensic evidence. Keep the active generation marker and required rollback snapshots protected. A reference TTL needs the [snapshot expiration process](https://iceberg.apache.org/docs/latest/branching/#audit-branch) to reclaim old snapshots. [Iceberg's maintenance guide](https://iceberg.apache.org/docs/latest/maintenance/) explains why deleting orphan files too early can destroy in-progress writes. Roll back only after checking whether later valid writes would be lost. Record a new generation and re-evaluate any downstream releases whose inputs changed.

Primary sources and practitioner accounts checked December 17, 2026.
