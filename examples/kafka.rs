//! Finite Kafka replay for a trusted, local, uncompressed summary topic.
//! See research/kafka.md for manifest semantics and the live smoke test.
use anyhow::{Context, Result, ensure};
use rskafka::client::{
    Client, ClientBuilder,
    partition::{OffsetAt, UnknownTopicHandling},
};
use sketchy::{
    Policy,
    stream::{Aggregator, Frame},
};
use std::{collections::VecDeque, io::Write, net::SocketAddr, time::Duration};

const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_RECORDS: i64 = 100_000;

async fn topology(client: &Client, topic: &str, n: usize) -> Result<()> {
    let found = client
        .list_topics()
        .await?
        .into_iter()
        .find(|t| t.name == topic)
        .context("unknown topic")?;
    ensure!(
        found.partitions.into_iter().eq(0..n as i32),
        "partition set differs from manifest"
    );
    Ok(())
}

fn decode(partition: usize, next: i64, physical: i64, value: Option<&[u8]>) -> Result<Frame> {
    ensure!(
        physical == next,
        "physical offset gap, expected {next} got {physical}"
    );
    let bytes = value.context("tombstone")?;
    ensure!(bytes.len() <= 128 * 1024, "oversized frame");
    let frame: Frame = serde_json::from_slice(bytes)?;
    ensure!(
        frame.partition == partition,
        "frame belongs to a different Kafka partition"
    );
    Ok(frame)
}

async fn read(
    address: SocketAddr,
    topic: &str,
    ends: &[i64],
    ticks: u64,
    mut engine: Aggregator,
) -> Result<Vec<u8>> {
    ensure!(
        address.ip().is_loopback(),
        "use a trusted loopback test broker"
    );
    ensure!(
        ticks > 0
            && ends.iter().all(|&end| (1..=MAX_RECORDS).contains(&end))
            && ends.iter().sum::<i64>() <= MAX_RECORDS,
        "expected positive tick count and 1..={MAX_RECORDS} total records with no empty partition"
    );
    let client = ClientBuilder::new(vec![address.to_string()])
        .max_message_size(2 * 1024 * 1024)
        .build()
        .await?;
    topology(&client, topic, ends.len()).await?;
    let mut queues = Vec::new();
    let mut bytes = 0;
    for (id, &end) in ends.iter().enumerate() {
        let p = client
            .partition_client(topic, id as i32, UnknownTopicHandling::Error)
            .await?;
        ensure!(
            p.get_offset(OffsetAt::Earliest).await? == 0,
            "partition {id} lost its prefix"
        );
        ensure!(
            p.get_offset(OffsetAt::Latest).await? >= end,
            "partition {id} shorter than manifest"
        );
        let mut next = 0;
        let mut queue = VecDeque::new();
        while next < end {
            let (records, high) = p.fetch_records(next, 1..262144, 500).await?;
            ensure!(
                high >= end && !records.is_empty(),
                "partition {id} stalled or truncated at {next}"
            );
            for record in records {
                if next == end {
                    break;
                } // Later appends are outside this manifest.
                let value = record.record.value.as_deref();
                bytes += value.map_or(0, <[u8]>::len);
                ensure!(bytes <= MAX_BYTES, "input payload exceeds 16 MiB");
                queue.push_back(
                    decode(id, next, record.offset, value)
                        .with_context(|| format!("partition {id} physical offset {next}"))?,
                );
                next += 1;
            }
        }
        queues.push(queue);
    }
    topology(&client, topic, ends.len()).await?;
    // Interleave partitions. Validate the entire manifest before exposing any output.
    let mut output = Vec::new();
    let mut emitted = 0;
    while queues.iter().any(|q| !q.is_empty()) {
        for queue in &mut queues {
            if let Some(frame) = queue.pop_front()
                && let Some(w) = engine.accept(frame)?
            {
                let line = serde_json::to_vec(&w)?;
                ensure!(
                    output.len() + line.len() < MAX_BYTES,
                    "output exceeds 16 MiB"
                );
                output.extend_from_slice(&line);
                output.push(b'\n');
                emitted += 1;
            }
        }
    }
    engine.finish()?;
    ensure!(
        emitted == ticks,
        "manifest expected {ticks} ticks, got {emitted}"
    );
    Ok(output)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [path, addr, topic, limits, count] = args.as_slice() else {
        anyhow::bail!("usage: kafka POLICY 127.0.0.1:PORT TOPIC END0,END1,... TICK_COUNT")
    };
    let policy: Policy = serde_json::from_reader(std::fs::File::open(path)?)?;
    let ends: Vec<i64> = limits
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let engine = Aggregator::new(policy, ends.len())?;
    let task = read(addr.parse()?, topic, &ends, count.parse()?, engine);
    let output = tokio::time::timeout(Duration::from_secs(30), task)
        .await
        .context("Kafka replay timed out")??;
    std::io::stdout().lock().write_all(&output)?;
    Ok(())
}

#[test]
fn physical_and_logical_coordinates_are_distinct() {
    let bytes = include_str!("stream.jsonl")
        .lines()
        .next()
        .unwrap()
        .as_bytes();
    assert_eq!(decode(0, 4, 4, Some(bytes)).unwrap().offset, 0);
    assert!(decode(1, 4, 4, Some(bytes)).is_err());
    assert!(decode(0, 4, 5, Some(bytes)).is_err());
    assert!(decode(0, 4, 4, None).is_err());
}
