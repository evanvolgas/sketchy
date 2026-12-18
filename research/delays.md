# What late data does to alarms

**A late partition can make good data look broken.** In a four-hour wall-clock simulation, closing each five-second window immediately produced 323 apparent changes in price mix that were absent from the source. Waiting eight seconds reduced these to three. The same choice also changes when a genuine outage becomes visible.

The experiment ran from 15:08:59 to 19:09:21 UTC on December 17, 2026. There were 2,880 windows, 43,200 unique batches, 3,790 extra deliveries and 3,028,421 simulated records summarized in those batches. The largest recorded wake-up lag was 106 ms. See [run metadata](results/run.json), [window counts and source truth](results/windows.csv), [Rust analysis](../examples/delays.rs) and [output](results/delays.log).

| Assignment strategy | Windows differing from truth | Wrong batch count | Wrong despite 15 batches | Extra apparent mix shifts | Confirmed null incidents out of 40 | Mean time to confirmation from start |
|---|---:|---:|---:|---:|---:|---:|
| By arrival | 1,681 | 1,470 | 211 | 50 | Uncertified | — |
| By arrival after deduplication | 1,103 | 878 | 225 | 48 | Uncertified | — |
| By event time, no grace | 702 | 702 | 0 | 323 | 29 | 20 s |
| By event time, 2 s grace | 689 | 689 | 0 | 298 | 29 | 22 s |
| By event time, 8 s grace | 317 | 317 | 0 | 3 | 32 | 28 s |
| By event time, 20 s grace | 42 | 42 | 0 | 0 | 40 | 30.875 s |

## What was measured

Three source partitions with different mixes each emit a batch every second. Within a window, each of the fifteen expected partition and second pairs occurs once at the source. Injected delays, duplicate delivery and stalls distort the observed mix. Each six-minute cycle includes one harmless promotion and one twenty-second period with a null rate of 22% instead of 0.5%. A different pass regenerates source counts from the seed. These are artificial data and clock-paced local scheduling. The simulator does not exercise a distributed broker.

A profile differs if any total rows, high values, nulls or batch count differs. The logged `wrong_count` column refers to **batch count**. With arrival-time deduplication, 225 wrong profiles still had fifteen batches. Only one wrong profile in that method had the correct total number of rows. Event-time methods deduplicate on both source partition and second and assign by source time, so fifteen unique batches really do cover a window in this fixture. A count alone does not generally prove that.

A mix shift means the fraction of high values among valid rows differs from the equally weighted nominal share of 22.67% by at least ten percentage points. Count it as extra only when the source window does not cross the same threshold. These are potential misleading readings before a completeness check. They are not notification counts.

A null spike means at least 10% null. All six methods saw all 160 individual spike windows, with no extras. A stricter confirmation requires **two consecutive complete spike windows during the same injected event**. Only event-time assignment can demonstrate the required membership here. Waiting for completeness sacrificed eleven confirmations with no grace. At 20 seconds of grace, 42 windows still missed a batch, yet all 40 incidents had enough consecutive complete windows to be confirmed.

For each confirmed incident, modeled latency is five seconds times the one-based index of the second qualifying window, plus the method's grace period. The raw log sums zero-based offsets. For 20 seconds of grace the mean is `5 × (47 / 40 + 1) + 20` seconds. The simulator writes all strategies at the longest deadline, so these are calculated eligibility times. A 20-second event may be over by delivery. Faster warnings based on incomplete data require their own policy and evaluation.

**Operational consequence.** Preserve distinct states for late, missing, empty and complete. Expose coverage risk before finalization. Keep partial windows out of reference training. Choose a deadline by replaying actual arrival delays against consumer deadlines. An upstream reconciliation or private release gate can prevent harm before a delayed monitor has enough evidence. See the [stream contract](streaming.md) and [alert preview](alerts.md).

## Reproduce the analysis in Rust

```sh
cargo run --locked --release --example delays -- research/results/windows.csv
```

The separate synthetic producer below is archived for reproducibility. It ran outside the Rust project runtime. Save the block as `stream_lab.py` with a trailing newline and use `python3 stream_lab.py new-directory --live` for a new four-hour run or omit `--live` to advance simulated time immediately. Scheduling variation can change arrival assignment. The archived observations provide the exact inputs used above.

```python
"""Local processing-time vs. event-time experiment. No external services.

Each simulated source sends one batch per second. Batches may be delayed,
redelivered, or stall behind a partition. The source manifest gives the true
number of batches, independently of the number of rows in them.
"""
import argparse
import csv
import hashlib
import heapq
import json
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

WIDTH = 5
PARTITIONS = 3
GRACES = (0, 2, 8, 20)
FIELDS = ("rows", "high", "nulls", "batches")


def utc():
    return datetime.now(timezone.utc).isoformat()


def batches(second, rng):
    # A cycle is 6 minutes. The incident repeats once per cycle, with benign
    # promotions, partial outages and replay bursts independently scheduled.
    w = second // WIDTH
    for p in range(PARTITIONS):
        n = rng.randrange(50, 91)
        high = (.03, .10, .55)[p]
        if 15 <= w % 72 < 19:
            high = min(1, high + .25)   # genuine, harmless promotion
        bad = 47 <= w % 72 < 51
        nulls = sum(rng.random() < (.22 if bad else .005) for _ in range(n))
        tail = sum(rng.random() < high for _ in range(n - nulls))
        delay = rng.uniform(.025, .75)
        if p == 2 and 25 <= w % 72 < 33:
            delay += 6
        if p == 1 and 46 <= w % 72 < 49:
            delay += 14
        if rng.random() < .007:
            delay += rng.uniform(4, 25)
        yield (second + delay, second, p, (n, tail, nulls, 1))
        if 58 <= w % 72 < 63 or rng.random() < .02:
            yield (second + delay + rng.uniform(.1, 3), second, p, (n, tail, nulls, 1))


def run(root, windows, live, seed):
    root.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    meta = dict(start=utc(), seed=seed, live=live, windows=windows, width=WIDTH,
                grace=GRACES, partitions=PARTITIONS,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (root / 'run.json').write_text(json.dumps(meta, indent=2))
    rng, queue = random.Random(seed), []
    next_send = 0
    seen = set()
    methods = ['truth', 'arrival', 'dedup'] + [f'event{g}' for g in GRACES]
    data = {k: defaultdict(Counter) for k in methods}
    written = 0
    copies = lag_max = late = 0
    with (root / 'windows.csv').open('w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['tick', 'method', *FIELDS])
        while written < windows:
            deadline = (written + 1) * WIDTH + max(GRACES)
            wake = min(deadline, next_send if next_send < windows * WIDTH else deadline,
                       queue[0][0] if queue else deadline)
            if live:
                time.sleep(max(0, start + wake - time.monotonic()))
            now = time.monotonic() - start if live else wake
            lag_max = max(lag_max, now - wake)
            while next_send < windows * WIDTH and next_send <= now:
                for msg in batches(next_send, rng):
                    heapq.heappush(queue, msg)
                next_send += 1
            while queue and queue[0][0] <= now:
                arrival, sec, part, values = heapq.heappop(queue)
                key = sec, part
                w, a = sec // WIDTH, int(now // WIDTH)
                payload = dict(zip(FIELDS, values))
                data['arrival'][a].update(payload)
                if key in seen:
                    copies += 1
                    continue
                seen.add(key)
                data['dedup'][a].update(payload)
                for g in GRACES:
                    if now < (w + 1) * WIDTH + g:
                        data[f'event{g}'][w].update(payload)
                if now >= (w + 1) * WIDTH + max(GRACES):
                    late += 1
            if now >= deadline:
                # Truth is regenerated in a separate pass below, independent
                # of which messages reached the consumer before finalization.
                for k in methods[1:]:
                    profile = data[k].pop(written, Counter())
                    writer.writerow([written, k, *(profile[f] for f in FIELDS)])
                written += 1
                fh.flush()
                if written % 180 == 0:
                    print(utc(), written, 'closed windows', flush=True)
        truth_rng = random.Random(seed)
        for w in range(windows):
            profile = Counter()
            unique = set()
            for sec in range(w * WIDTH, (w + 1) * WIDTH):
                for _, s, p, counts in batches(sec, truth_rng):
                    if (s, p) not in unique:
                        profile.update(dict(zip(FIELDS, counts)))
                        unique.add((s, p))
            writer.writerow([w, 'truth', *(profile[f] for f in FIELDS)])
    meta.update(end=utc(), elapsed_seconds=time.monotonic() - start,
                max_wake_lag_seconds=lag_max, copies_received=copies,
                received_after_max_grace=late, unique_received=len(seen))
    (root / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--windows', type=int, default=2880)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--seed', type=int, default=41027)
    args = parser.parse_args()
    run(args.output, args.windows, args.live, args.seed)

```
