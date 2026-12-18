# Finite Kafka replay

The [Rust source example](../examples/kafka.rs) reads one JSON [summary frame](streaming.md) per Kafka record value. It verifies an externally supplied cut of the topic, produces JSON Lines of finalized windows and exits. Run it as a separate adapter. Broker access stays outside the MCP and HTTP servers. The example is a local integration test and reference implementation for finite replays. It has no continuous consumer group, checkpoint store, automatic offset reset, production auth or TLS.

## Why the manifest matters

A log boundary alone cannot establish which events should have arrived. [Uber’s Chaperone engineering post](https://www.uber.com/gb/en/blog/chaperone-audit-kafka-messages/) explains the value of independent counts along the delivery path. A producer or auditor should publish the partition list, exclusive end offsets and expected tick count only after it reconciles every source partition. Mark a known coverage failure with an explicit `missing` frame. That yields an incomplete window. An absent frame can leave the replay unfinished, in which case the program exits with an error.

For example, `7,8 4` means two partitions, offsets 0 through 6 on the first and 0 through 7 on the second, closing ticks 0 through 3. Use a dedicated immutable topic generation for each series. Read only from a trusted local cluster whose advertised listeners are local. The bootstrap check requires a loopback IP, and the Kafka client follows broker metadata after bootstrap.

* [Kafka offsets can skip positions](https://kafka.apache.org/41/javadoc/org/apache/kafka/clients/consumer/KafkaConsumer.html), including on compacted and transactional topics. This adapter intentionally rejects gaps. Use non-compacted, non-transactional **uncompressed** logs retained from physical offset zero. Compression features are disabled on [rskafka 0.6](https://docs.rs/crate/rskafka/0.6.0/features). Do not treat a rejection as proof of event loss.
* The [partition API](https://docs.rs/rskafka/0.6.0/rskafka/client/partition/struct.PartitionClient.html) warns that offset lookups can become stale. Replay checks the partition set twice, checks retained ranges, checks each physical offset and checks that the physical partition matches the frame. It stops at the supplied end even if more records appear. It cannot identify a topic deleted and recreated with the same name, partitions and compatible values. Protect generation identity and the manifest separately.
* The logical frame sequence tracks duplicates independently of Kafka offsets. A retry appended at a new physical offset can still carry the same logical sequence. Empty partitions need explicit watermarks certifying zero rows for each empty tick. An empty log, a gap, a tombstone, a stalled fetch, a partial tail, excess partition skew or a mismatched tick count fails the run.
* This example buffers input and output until validation finishes. Limits are 100,000 records across at most 256 partitions, 128 KiB per payload and 16 MiB each of input payloads and output. Actual memory includes parsed data and client buffers. A 30-second Tokio timeout bounds network waits. It never commits offsets. For reliable delivery, write to a temporary file and publish it only on successful exit, since stdout itself can fail mid-write.

## Reproduce locally

Use Docker, the [Apache Kafka image](https://kafka.apache.org/quickstart/) and kcat. Reserve local port 39192. Run the following in a fresh shell from the repository root. The exit trap removes only the disposable broker launched here.

```sh
set -eu
cargo build --locked --example kafka
cargo build --locked --bin sketchy
broker=127.0.0.1:39192
id=$(docker run --detach --rm -p "$broker:39192" \
  -e KAFKA_ADVERTISED_LISTENERS=PLAINTEXT://$broker \
  -e KAFKA_AUTO_CREATE_TOPICS_ENABLE=false \
  -e KAFKA_PROCESS_ROLES=broker,controller -e KAFKA_NODE_ID=1 \
  -e KAFKA_LISTENERS=PLAINTEXT://:39192,CONTROLLER://:9093 \
  -e KAFKA_CONTROLLER_LISTENER_NAMES=CONTROLLER \
  -e KAFKA_LISTENER_SECURITY_PROTOCOL_MAP=CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT \
  -e KAFKA_CONTROLLER_QUORUM_VOTERS=1@localhost:9093 \
  -e KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR=1 apache/kafka:4.3.1)
trap 'docker stop "$id" >/dev/null' EXIT
docker exec "$id" /opt/kafka/bin/kafka-topics.sh --bootstrap-server "$broker" \
  --create --topic sketchy --partitions 2 --replication-factor 1
for i in 0 1; do
  grep -F "\"partition\":$i," examples/stream.jsonl | \
    kcat -b "$broker" -P -p "$i" -t sketchy -X compression.codec=none
done
target/debug/examples/kafka examples/stream-policy.json "$broker" sketchy 7,8 4 |
  target/debug/sketchy replay examples/stream-policy.json
```

## Live smoke test, 2026-12-17

On Apache Kafka 4.3.1, the 15 records yielded four JSON lines byte-for-byte equal to the output of `target/debug/sketchy stream examples/stream-policy.json 2 < examples/stream.jsonl`. The duplicate was counted once. The incident opened at tick 2 and remained active through tick 3’s missing coverage. Every rejected manifest below exited unsuccessfully with empty stdout.

| Exclusive ends | Ticks | Observed result |
|---|---:|---|
| `7,9` | 4 | Rejected end beyond the log |
| `7` | 4 | Rejected absent partition |
| `6,8` | 4 | Rejected partial final tick |
| `6,7` | 4 | Rejected three complete ticks when four were required |
| `0,8` | 4 | Rejected empty partition |
| `7,8` | 4 | After appending a partition 1 frame to partition 0, reproduced the original four lines |
| `8,8` | 4 | With that same append in scope, rejected the partition mismatch |

The offline test `cargo test --locked --example kafka` also covers a synthetic physical gap and tombstone. These tests exercise a single trusted broker and small inputs. They establish no throughput or failover guarantee.
