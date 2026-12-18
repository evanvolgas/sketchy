# Product development log

December 17, 2026 · Second research and implementation block · All times UTC

**Working hypothesis.** A data team can try Sketchy as a release check after a dbt build. A Rust job verifies which tests ran, reconciles the private output against an independent source, and hands the existing publisher a decision. The same engine should be useful to an orchestrator without dbt.

| Start | Work | Evidence |
|---|---|---|
| 19:46 | Three agents started separate dbt, PostgreSQL and Snowflake investigations. | Local paths under `integrations/`. |
| 19:47 | Started a four-hour PostgreSQL trial after a smoke run of 24 drafts. | [Rust harness](../examples/qualification.rs) · [recorded close times](results/product/timed.jsonl). |
| 19:49 | The dbt checker passed the valid build, rejected two incorrect prices and held an omitted test despite a successful build. | [Checker](../src/dbt.rs) · [Unit tests](../tests/dbt.rs). |
| 19:51 | Added a separate trusted PostgreSQL job and a five-scenario dbt pilot. | [Collector](../src/pg.rs) · [Demo script](../integrations/pilot/demo.sh). |
| 19:53 | Five dbt scenarios produced the expected decisions. | [dbt rehearsal](dbt-path.md) · [PostgreSQL pilot](postgres-path.md) · [Snowflake trial](snowflake-path.md). |
| 19:55 | Restart and concurrency tests passed for SQLite journal. Began following the timed trial with separate CLI processes, exact retries and conflicting deliveries. | [Journal](journal.md) · [Restart harness](../integrations/pilot/recover.sh). |
| 19:56 | Added a sixth case, changing a previously valid table after dbt reports success. | [Competitive comparison](positioning.md) · [Adversarial review](dbt-review.md). |
| 19:58 | Added an offline walkthrough, CLI summaries, schema discovery, test-set binding and routing costs. | [First-use review](onboarding-review.md) · [Score interruptions](attention.md). |
| 20:00 | The combined six-case pilot kept the old head visible until the corrected draft passed. | [Integrated workflow](../integrations/pilot/README.md) · [Trial design](pilot-design.md). |
| 20:06 | Verified the Rust suite, both optional build configurations, local databases, guarded publication and offline Snowflake bridge. | [Collector benchmark](collector-benchmark.md) · [PostgreSQL controls](../integrations/postgres/README.md). |
| 20:47 | First 120 scheduled drafts processed 1,209,840 rows. There were 65 passes, 35 holds and 20 rejections. | The recovery harness skipped 120 repeats and rejected 10 conflicting deliveries. |
| 20:49 | Grouped history profiles in batches of 16. Froze the two collector builds and started an alternating performance comparison. | [Paired study](paired.md). |
| 20:52 | Added a breakdown of missing, extra, ambiguous and changed records. Began separate install and routing studies. | [Collector](../src/pg.rs) · [Pressure cases](../integrations/pilot/pressure.sh). |
| 20:53 | Connected a scheduled release to independent proof of reader visibility. | [Observation adapter](../src/observation.rs). |
| 20:57 | A real guard commit produced an independently read publication record. The rehearsal recorded one final scheduled close across six attempts. | [Connect a release](journal.md#connect-a-real-release). |
| 20:58 | Added an option to require a second healthy tick after a routing failure. Set the criteria for a release experiment on the public retail data. | [Recovery tradeoffs](recovery.md) · [Retail protocol](retail-pilot.md). |
| 21:00 | The installation review verified a local package with an explicit file list and a working offline demo. | [Installation checks](install-review.md). |
| 21:08 | Two runs of 520 timed invocations confirmed matching receipts across original and grouped collectors. | [Performance comparison](paired.md). |
| 21:10 | A stale price list rejected every authorized discount on 111 trading days. A ledger with the same swaps passed every case. | [Retail results](retail-pilot.md). |
| 21:11 | Added an optional version and closure check, including row-level stamps in the active ledger. | [Control identity](../src/pg/ledger.rs). |
| 21:14 | Repeated all 777 retail cases with and without control readiness. Only stale controls changed from rejection to hold. | [Replays](retail-pilot.md#reproduce). |
| 21:15 | The main suite passed 101 tests plus five live database tests, 93 tests in the reduced build, the six-stage rehearsal and pressure cases. | [PostgreSQL regression](../integrations/pilot/pressure.sh). |
| 21:16 | Timed 180 additional audits of the diagnostic build. Median was 809 ms for 100,000 draft rows and sixteen matching history windows. | [Collector results](collector-benchmark.md#repeat-on-the-current-collector). |
| 21:24 | Four concurrent readers nearly doubled tail latency over two, with little extra throughput. | [168 concurrent audits](concurrency.md). |
| 21:48 | Two hours of the scheduled trial completed, with 240 retries suppressed and 20 conflicting observations refused. | [Qualification](qualification.md). |
| 21:49 | Tested a separately numbered confirmed reader issue within an open episode. | [Impact identity](impact.md). |
| 21:50 | Started a 90-minute guarded PostgreSQL rehearsal after an 18-attempt smoke run. | [Publisher cycle](../integrations/pilot/cycle.sh). |
| 21:52 | Connected a long-lived stdio MCP observer to the publisher's journal and verified each new close. | [MCP client](../examples/follow.rs). |
| 21:55 | Full suite passed 103 tests, five database cases, 94 reduced tests and six offline Snowflake checks. | [Release workflow](../integrations/pilot/README.md) · [Snowflake](../integrations/snowflake/README.md). |
| 22:48 | Three hours complete. On a separate reader path the journal matched 114 guarded publication outcomes at the checkpoint. | [Timed trials](qualification.md). |
| 22:49 | Started a fresh build from the source archive and replayed the 480-draft protocol with the updated release. | [Local install](install-review.md). |
| 22:53 | A fresh extraction built with cached dependencies, passed the offline demo and ran all six dbt cases. | [Install review](install-review.md). |
| 23:04 | Verified continuity after the development server restarted. The timed runner, PostgreSQL publisher and independent observers were still processing ticks. | [Trial methods](qualification.md). |
| 23:21 | Confirmed 90 commits across 180 attempts and 20 revoked passes. Every journal record matched the long-lived MCP connection and a 14-page HTTP readback. | [Publisher evidence](results/product/cycle.jsonl) · [MCP](results/product/mcp.jsonl). |
| 23:47 | Completed 480 drafts after 14,400.121 seconds. All 480 retries were suppressed and all 40 conflicts refused. | [Drafts](results/product/timed.jsonl) · [Journal](results/product/journal-timed.jsonl). |
| 23:48 | Checked 220 unique event IDs through the journal cursor. Verified the independent replay and three routing studies against the final log. | [Qualification report](qualification.md). |

The timed experiment uses one network-isolated PostgreSQL 17 instance with synthetic orders. A frozen copy of the initial Rust audit and routing logic processes a new database transaction every thirty seconds. It intentionally injects promotions, stale evidence, swapped prices and unit errors. Its publication confirmations are simulated. This trial measures the distinction between a draft decision and a proposed interruption. Separate integration checks exercise the newer read-only collector, dbt artifacts and guarded publication.
