# Streaming drift without mistaking lag for a broken feed

[Four-hour Rust replay](timing.md) · [Four-hour late data experiment](delays.md) · [Alert routing preview](alerts.md)

During a partition outage, a monitor can see a perfectly consistent distribution of the wrong population. In a three-partition example, suppose each partition contributes 1,000 rows and the shares above a threshold are 3%, 10% and 55%. The correct combined share is 22.67%. Losing the last partition produces 6.5%, a spurious 16.17 percentage point shift. Waiting indefinitely would also hide a real failure.

**Recommendation** — use event-time windows, require an independent record of coverage and monitor delays separately. Score the distribution only on a finalized population. Send one coverage incident per failing feed when its agreed deadline passes. Include the last valid tick and affected monitors. A backend health check alone cannot establish that the right data arrived.

## What ships

[The Rust adapter](../src/stream.rs) accepts newline-delimited partition summaries on stdin. It also exposes `Aggregator::new`, `accept` and `finish` for embedding. Each accepted frame produces zero or one [Window](../src/lib.rs). This is a transport-independent combiner. Broker clients, source authentication, watermark generation, durable checkpoints, timeouts and notification delivery belong to upstream or downstream systems.

Run the supplied two-partition example from the project root, in a shell that supports pipefail.

```sh
cargo build
set -o pipefail
target/debug/sketchy stream examples/stream-policy.json 2 < examples/stream.jsonl |
  target/debug/sketchy replay examples/stream-policy.json
cargo test --test stream
```

| Tick | What arrives in [the fixture](../examples/stream.jsonl) | Expected result |
|---|---|---|
| 0 | 20 priced rows, one later window already buffered | Train on bins [16, 4] |
| 1 | One duplicated partition batch, four nulls among 20 distinct rows | 20 percentage point rise, one breach |
| 2 | The same null rate a second time | One incident opens |
| 3 | One confirmed empty partition and one missing partition | Incomplete, incident stays open |

The [tiny policy](../examples/stream-policy.json) trains on one tick to exercise the protocol. Treat its cutoffs as test values. [Integration tests](../tests/stream.rs) include 1,000 deterministic windows across four partitions with repeated deliveries, validated against separately summed counters. They cover ordering, gaps, invalid counts, explicit missing versus confirmed empty, EOF, excessive skew and late data. These tests establish behavior for constructed inputs. They do not measure detection power or broker throughput.

## Wire contract

A series fixes the source epoch, partition membership, inclusion rules, event timestamp field, unit, timezone, first scheduled boundary and cadence. Use integer tick zero for the first agreed interval, then contiguous half-open intervals. Anchor tick zero to the same calendar phase as the baseline. Changing a source, filter, mapping, partition scheme or time convention requires a new epoch. Use the same series and [layout](prototype.md) on every frame.

```json
{"series":"orders.v1","layout":{"column":"price","cuts":[10]},"partition":0,"offset":0,"tick":0,"payload":{"batch":{"bins":[8,2],"nulls":0,"invalid":0}}}
{"series":"orders.v1","layout":{"column":"price","cuts":[10]},"partition":0,"offset":1,"tick":0,"payload":{"watermark":{"rows":10}}}
{"series":"orders.v1","layout":{"column":"price","cuts":[10]},"partition":0,"offset":2,"tick":1,"payload":"missing"}
```

- Partition IDs run from 0 through P−1. A logical offset is a dense per-partition envelope sequence beginning at zero. Both control frames and data advance it. Redeliveries must preserve the original ID, tick and payload. Retrying under a fresh ID defeats envelope deduplication.
- Each batch is a disjoint increment for one event-time tick. Batches may arrive out of tick order while their respective partition remains open. Bin counts plus nulls and invalid values must account for all included rows. Deduplicate business event IDs before aggregation. Replacement updates, deletes and CDC retractions require materializing the desired population first. Summing an entire changelog would overweight frequently amended rows.
- A watermark closes exactly one partition tick in order, starting at zero. Its `rows` covers **all** accepted rows of the partition for that tick, including nulls and invalids. Compute this count from an independent manifest or source audit for the same population. Recounting the received frames can detect transport mistakes only. Counts cannot detect loss canceled by equal duplication. A stronger deployment also reconciles event identities or disjoint source ranges before certification.
- A watermark with zero rows confirms an empty partition. If the producer cannot certify coverage, it may close the tick with `"missing"` through the same sequencer. This consumes the tick permanently. Do not manufacture frames from a second writer when a source dies.
- A window emits when all P partitions have closed that tick. The first missing marker makes the eventual window incomplete with zeroed counters. The [monitor](../src/monitor.rs) then skips scoring and training, interrupts consecutive streaks and retains open incidents. A silent partition stalls release. Detect this independently even when stdin is idle.

## Error and restart contract

| Condition | Local behavior | Operational response |
|---|---|---|
| Identical replay among the last eight accepted offsets of that partition | Ignored, including old watermarks | Keep the original sequence number |
| Older replay, conflicting content, offset gap, skipped marker, row mismatch or layout change | Reject before applying the frame | Restore the missing frames or rebuild from trusted source data |
| New arrival after that partition has finalized the tick | Reject even if another partition still lags | Quarantine the record, identify affected assessments, reconstruct a corrected history |
| No progress from one partition | Hold open ticks, reject when skew reaches the buffer limit | Identify the lagging partition, throttle peers upstream and surface coverage loss |
| Empty input or EOF before all started ticks finalize | Error | Reconcile the manifest and last committed output |

A rejected frame leaves the in-memory aggregator unchanged. The command exits on the first error. Previously emitted lines may already have reached the consumer. A stream truncated exactly between windows can look valid. Check the expected final tick against a manifest for bounded runs. For offline replay, discard a failed output file and restart from zero. For a live service, preserve a durable inbox and atomically commit source positions, the per-partition sequence map, pending counters, monitor state, immutable windows and an incident outbox or an equivalent idempotent replay log. Use unique keys for source epoch, series, tick and revision. Retain earlier decisions and mark any superseded assessments. Dispatch by stable incident ID only after commit. The stream command alone makes no across-restart delivery guarantee.

The implementation limits each line to 128 KiB including the delimiter, partitions to 256, and in-flight ticks to 128 starting at the next global output tick. A tick 128 ahead is rejected. In addition to the policy and parser buffers, raw counters for P partitions, W outstanding ticks, B bins and H replay frames per partition cost at most approximately `8 × [W × (B + 2 + P) + P × H × (B + 2)]` bytes of logical integer payload, excluding allocation slack, keys and metadata. At P=256, W=128, B=1,025 and H=8 this is roughly 17.3 MiB per series. Repeated series multiply memory, so cap aggregate concurrency. For subsecond ticks with minute-scale disorder, use upstream alignment or a durable window store. Increasing a per-series buffer without bounding the number of series is unsafe.

## Evidence behind the design

Practitioner reports and vendor documentation below were read on 2026-12-17. The implementation choices here are local proposals.

- [Uber’s Chaperone engineering report](https://www.uber.com/gb/en/blog/chaperone-audit-kafka-messages/) describes inconsistent clocks generating false discrepancies across tiers. Its independent audit caught a replication loop that service alerts missed. This motivates an explicit event clock and a separate completeness check.
- [Krones and AWS](https://aws.amazon.com/blogs/big-data/krones-real-time-production-line-monitoring-with-amazon-managed-service-for-apache-flink/) report clock skew after initially tuning lateness against historical arrivals. [Nexthink’s deployment](https://aws.amazon.com/blogs/big-data/how-nexthink-built-real-time-alerts-with-amazon-managed-service-for-apache-flink/) exposed both delayed joins and premature closes when input speeds diverged. A liveness timeout can bound waiting, but using it to declare a partition empty risks biasing the population.
- [John Roesler’s Kafka Streams post](https://www.confluent.io/blog/kafka-streams-take-on-watermarks-and-triggers/) explains why irreversible side effects benefit from final-only aggregation. [Confluent’s DSL reference](https://docs.confluent.io/platform/8.4/streams/developer-guide/dsl-api.html) describes closing windows after the grace period in stream time. Select an explicit grace period and avoid feeding successive snapshots as additive batches.
- [Flink’s event-time guide](https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/) explains out-of-order events and watermarks. [Its generation guide](https://nightlies.apache.org/flink/flink-docs-stable/docs/dev/datastream/event-time/generating_watermarks/) covers idleness and alignment. The adapter’s per-tick row certification is an additional assumption, stronger than progress in event time alone.

## Adapter plans

| Source | Proposed mapping and pitfall |
|---|---|
| Kafka, including Flink or Kafka Streams jobs | Store topic identity, partition and broker offset range separately. Translate finalized disjoint batches and control messages into a durable dense sequence. [Kafka’s consumer contract](https://kafka.apache.org/41/javadoc/org/apache/kafka/clients/consumer/KafkaConsumer.html) permits nonconsecutive offsets, including for transactional and compacted logs. Do not treat skipped physical offsets as evidence of loss. |
| Kinesis Data Streams | Track shard lineage and checkpoint the logical writer. [AWS documents](https://docs.aws.amazon.com/streams/latest/dev/kinesis-record-processor-duplicates.html) producer duplicates with distinct sequence numbers. Deduplicate by business ID. [The Flink connector guide](https://aws.amazon.com/blogs/big-data/introducing-the-new-amazon-kinesis-source-connector-for-apache-flink/) distinguishes publication time from application time and explains throttling fast shards. |
| Google Cloud Pub/Sub | Deterministically assign an adapter partition using the producer identity or a stable routing key. Sequence and deduplicate before constructing frames. [Google’s exactly-once scope](https://docs.cloud.google.com/pubsub/docs/exactly-once-delivery) depends on subscription type, region and message identity. Commit downstream state before acknowledging and retain application-level identity across republishing. |

## Tuning coverage and detection together

For each candidate grace period, hold the source events and corruption labels fixed. Vary partition-specific delays, replay bursts, skew, outage duration and selective loss of a high-value cohort. Compare results with an independently reconstructed final history. Report deadline misses, finalization delay, incorrectly certified windows, incomplete windows, incident recall by deadline, false incidents per monitored day and recovery delay. A labeled failure hidden behind an incomplete window still counts as a missed data incident unless a separate coverage escalation satisfies the agreed objective. Track those two outcomes separately. Select the shortest grace period satisfying both the missed-incident target and the operator attention budget on held-out intervals. If none qualifies, leave automated paging disabled and fix coverage or change the deadline.
