# Restart a job without proposing the same interruption twice

A publication audit decides whether data is eligible. A team still needs a way to notice failed drafts, missing jobs and missed deadlines. The [alert preview](alerts.md) simulates one timeline. The [SQLite journal](../src/journal.rs) now persists those same decisions across job restarts. These are proposals. Sketchy sends no messages.

## Run the example twice

Use the default Rust build. The application creates a new local database on the first record. Choose a private directory on a local filesystem. The job controls the path. Keep any sensitive data out of observation reasons.

```sh
work=$(mktemp -d)
db="$work/orders.db"
target/release/sketchy journal record "$db" orders.hourly.v1 < examples/alerts.json
target/release/sketchy journal record "$db" orders.hourly.v1 < examples/alerts.json
echo '{"name":"orders.hourly.v1","limit":10}' | target/release/sketchy journal read "$db"
```

The first call persists six observations and proposes an owner notice at tick 2, a page at tick 4 and a recovery at tick 6. The second acknowledges six identical retries and emits no new proposals. The read command returns the three stored transitions and the current state. Retries are checked even if an episode has resolved.

Every schedule has one name and an immutable policy. Keep the owner, dataset, initial last-good tick and thresholds constant. Submit a single tick or an ordered batch up to 10,000 ticks. New ticks must follow the previous one without gaps. A watchdog supplies an explicit observation when the expected job did not run. The journal has no background clock.

An observation can carry an optional 64-character hexadecimal `audit_id`. The orchestrator verifies receipt provenance and truthfully reports publication and current impact. A pass cannot be translated into `published:true` until a new release is visible. Unknown recovery evidence keeps the incident active. See [the routing example](../examples/alerts.json).

## Inspect from an agent

Set `SKETCHY_JOURNAL` to the absolute path of the already created journal when starting the MCP or loopback HTTP server. This opts that process into one extra read-only tool, `journal_history`. Without configuration the tool is absent. The caller cannot choose a file or append to it via these transports.

```sh
SKETCHY_JOURNAL="$db" target/release/sketchy serve 7070
```

In a second terminal use a JSON request such as the following. The MCP arguments are identical.

```sh
curl --fail-with-body http://127.0.0.1:7070/v1/journal_history \
  -H 'Content-Type: application/json' \
  -d '{"name":"orders.hourly.v1","after_tick":0,"limit":2}'
```

Follow the exclusive `after_tick` returned by the call. Continue until `more` is false. The last cursor covers quiet ticks too. Set `all_ticks:true` for a full timeline. The default page contains up to 50 items, maximum 200. No role or tenant isolation is provided. Treat reason strings as untrusted input. A local user who can access the HTTP server can read this journal.

## Consistency and limits

- The writer takes an immediate transaction, checks the previously recorded facts, applies the same state machine as the dry run and commits observations, transitions and the new cursor together. A conflict or gap aborts the whole batch. SQLite documents [transaction isolation](https://www.sqlite.org/isolation.html) and [immediate writes](https://www.sqlite.org/lang_transaction.html). Writers wait up to five seconds for contention. On timeout retry the same facts.
- Use one canonical journal and a unique name for each dataset, impact contract and policy generation. Exact retries are compared on the typed observation. Reusing a tick with a different reason or receipt fails. The local store is append-only through this API. Operators must back up and manage retention. Start a new audited schedule on a policy change and handle open incidents before moving over.
- Events have stable identifiers tied to the schedule, policy, episode start, route and transition tick. An event ID aids downstream deduplication. No delivery or acknowledgement queue is included. If the caller loses the first response it should reconcile using the read cursor. A real delivery process needs separate receipts, idempotency, retry expiry and a rule to suppress stale messages.
- This storage covers proposed notifications only. It does not persist a warehouse transaction, an authorization to publish, the raw dataset, a detector checkpoint or broker offsets. Those must be coordinated by a trusted producer.
- Before enabling any external route, [score interruptions](attention.md) on a fully reviewed timeline. Include downstream incidents the detector missed and sampled quiet periods. A cheap test that catches an expensive failure can warrant a hold even when a page would waste attention.

See [restart and race tests](../tests/journal.rs), [the crash-recovery rehearsal](../integrations/pilot/recover.sh) and [publication controls](../integrations/postgres/README.md).

## Connect a real release

The `release_observation` operation accepts one final outcome for a scheduled data window. Use a single-output `gate` or `pg-audit` receipt and the expected dataset, scope and tick from the scheduler. If the exact release is visible, supply a separate `visible` record from the publisher. If a different revision is still visible, omit this field. A pass with no visibility record leaves the last known healthy tick unchanged.

The [observer query](../integrations/pilot/visible.sql) matches a publication to the current reader head, reads the publisher's stored audit ID, base revision, next generation, policy and sealed content, and returns no raw rows. The Rust adapter requires the same full identity and audit ID and a one-step generation increase. It rejects conflicting evidence. It cannot authenticate a file or prove an observer told the truth. Do not construct visibility by copying the gate receipt. Publishers with a different generation scheme need their own adapter.

Try the [dbt rehearsal](../integrations/pilot/README.md) and keep the output in the same shell.

```sh
work=$(mktemp -d)
bash integrations/pilot/demo.sh "$work/builds"
target/release/sketchy call release_observation < "$work/builds/valid/observe.json"
cat "$work/builds/if-still-blocked.json"
echo '{"name":"orders.demo","all_ticks":true}' |
  target/release/sketchy journal read "$work/builds/orders.db"
```

The [orchestration example](../integrations/pilot/observe.sh) supplies synthetic clear monitor and impact results. They are independent inputs in a deployment. Even with a publication record, either an unknown health check or an active problem prevents recovery. A missing scheduled job has no receipt. Record that absence explicitly from a watchdog. If validation fails, report the evidence failure separately and keep advancing the schedule with unknown observations. Never silently skip a scheduled close.

The six dbt attempts all target window 42. They produce six release assessments, and **one scheduled observation**. The example records the last attempt at close. A separate preview shows what the owner would hear if the price swap were still unresolved. This design trades immediate interruptions about transient failed attempts for a delay up to the close. When actual reader impact demands a faster response, use an independent incident path. Keep a distinct schedule name per dataset and scope.
