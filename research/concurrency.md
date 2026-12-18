# Concurrent PostgreSQL audits

**Start with two simultaneous readers on a comparable two-CPU database.** Moving from one to two increased throughput by 89% and p95 latency by 10%. Four readers added only 2% throughput over two while nearly doubling p95. Check this limit against the actual tables and available CPU before adopting it.

## Latency and throughput

The [benchmark](../integrations/pilot/concurrency.sh) ran 24 synchronized groups at each reader count against the same warm database. Each reader launched a fresh `pg-audit` process. All 168 timed audits returned the same checked pass receipt, including the candidate digest, zero ledger differences and shape score, and counts for 100,000 draft rows, 100,000 ledger rows and 1.6 million historical rows.

| Readers | Audits | Min (ms) | Median (ms) | P95 (ms) | Max (ms) | Audits/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 24 | 813 | 854 | 883 | 961 | 1.169 |
| 2 | 48 | 866 | 890 | 972 | 1,000 | 2.209 |
| 4 | 96 | 1,635 | 1,737 | 1,934 | 1,982 | 2.255 |

Each latency covers process startup, connection, read-only repeatable-read transaction, rollback, scoring, output capture and exit. A group starts at the shared release signal and ends when its last process finishes. Audits per second equal completed audits divided by the sum of those group durations, excluding harness work between groups. There is no replacement traffic when an individual process finishes early. P95 is the nearest-rank observation among all requests at that reader count. Requests in one group share conditions, so these samples give limited evidence about rare delays.

Within individual rounds, two readers beat one on throughput in all 24 comparisons. Four beat two in 17 rounds, with outcomes ranging from 7% lower to 9% higher. The largest gap between process launch calls within a group was 0.11 ms. Even in the least-overlapping multi-reader group, all invocations overlapped for 866 ms. This measures overlap at the CLI. Individual SQL statements can execute at different times.

## Database resource use

| Readers | Mean CPU cores used | Quota periods throttled | Median starting MiB | Median sampled high MiB | Largest sample MiB |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.98 | 0% | 367 | 470 | 478 |
| 2 | 1.93 | 25% | 367 | 574 | 595 |
| 4 | 2.01 | 96% | 366 | 777 | 806 |

The observer reads Linux [cgroup v2 counters](https://docs.kernel.org/admin-guide/cgroup-v2.html) inside the PostgreSQL container. Each group's starting memory is a prelaunch `memory.current` reading. The sampled high is the maximum of readings requested after each 50 ms wait without a completed process. Sample timestamps mark receipt at the host. These values include all database processes, shared buffers, page cache, kernel charges and the observer. They exclude the host Rust clients and Docker VM overhead.

The median increase from the prelaunch reading to the sampled high was 103, 207 and 411 MiB per group respectively. The largest sampling gap was 157 ms, so a brief peak can escape observation. The kernel recorded a **whole-container peak of 819 MiB** in `memory.peak` across setup, warm-up and measurement. Swap was disabled. Memory limit hits and out-of-memory events were both zero.

Mean CPU use divides the change in `cpu.stat` usage by elapsed time from the prelaunch reading to the reading after the final process finished. The throttling percentage divides throttled scheduling periods by total reported periods. It measures how often quota enforcement occurred. It cannot directly quantify lost work or time spent waiting for CPU. A short interval can straddle quota periods, so observed usage can slightly exceed two cores.

The observer collected [pg_stat_statements](https://www.postgresql.org/docs/17/pgstatstatements.html) counters for the collector role after each group. Every audit executed one ledger and digest statement and one history statement. Mean execution time for these two statements rose from 390 and 417 ms with two readers to 765 and 837 ms with four. Every group recorded zero shared block reads. Each audit wrote 6,512 KiB of PostgreSQL temporary blocks. This counter does not measure physical disk traffic.

## What this can establish

This compares small bursts of simultaneous readers scanning identical data with a two-CPU quota and 1 GiB memory limit. The measured result applies to this job and hardware. It does not predict sustained queueing latency, cold reads, remote connections, contention with production writers, simultaneous audits of different tables, or the cost of dbt, sealing, publication or notifications. There were no injected errors. This is a performance and repeatability check.

## Reproduce

From the repository root with Rust, jq, OpenSSL and Docker exposing Linux cgroup v2, run

```sh
cargo build --release --locked
out=$(mktemp -d)/results
bash integrations/pilot/concurrency.sh "$out"
```

The script copies the release binary and starts a disposable loopback-only PostgreSQL 17.12 container. The collector has a separate non-admin login with SELECT on the synthetic tables and a four-connection limit. Each window uses unique order IDs with 100 evenly repeated price levels. History is ordered and indexed by tick. The job uses the [pilot policy](../integrations/pilot/orders.json) in append mode without dbt or the optional ledger readiness check. It includes ledger diagnostics, exact reconciliation, ordered SHA-256 digest and one grouped history query per audit.

One control launch and one warm-up group per reader count precede measurement. Each round visits all three reader counts. The schedule repeats all six orders four times to balance positions in a round. The harness checks every receipt byte for byte after timing. It stops on failed receipts, container memory pressure (including a lifetime peak at 90% of the cap), a host load average of at least 56 or a group taking at least 15 seconds. These are safeguards for this local experiment. The December 17, 2026 run used Apple M4 Pro, macOS 27.0.1 and Docker Desktop. The host was shared. Its one-minute load average ranged from 15.13 to 18.27 before timed groups. PostgreSQL used 256 MiB shared buffers and 4 MiB work memory with JIT and parallel queries disabled. TCP was local without TLS.

See the [binary, job and receipt hashes and container settings](results/product/concurrency-env.txt), [per-group measurements](results/product/concurrency.jsonl) and [summary CSV](results/product/concurrency-summary.csv).
