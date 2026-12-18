# What does a quieter monitor miss?

**The same null-rate change can require different actions for staging and for monitoring.** Holding a suspect draft for a check may prevent a one-window fault from reaching readers. Requiring two consecutive windows to notify an owner can reduce interruptions, but a one-window fault may disappear before the second measurement. A missing observation creates another way to lose confirmation.

## Four-hour Rust experiment

The [Rust simulation](../examples/soak.rs) ran from 15:13:58 to 19:13:58 UTC on December 17, 2026, over 14,400.126 seconds of monotonic time. Each second it produced one synthetic window with twelve partitions in shuffled order. Across 14,400 windows, the adapter handled 12,152 duplicate batch deliveries and marked 162 windows incomplete. The highest recorded timer delay was 78 ms. Every complete profile was checked against source counts. Every incomplete window had to return an explicit incomplete flag with empty counters. The run used local memory and scheduled sleeps. It exercises ordering and coverage logic at a fixed cadence. It is not a load test.

Each of the four hours began with fresh training on 12 complete observations in each of four recurring slots. Random generation continued across hours. Each hour contained 30 injected incidents, ten lasting one tick and twenty lasting five. Null-rate increases varied from three to 9.5 percentage points. Some harmless spikes were larger than the weaker injected faults. A second shape rule surfaced promotions for review only. Only the null rule opened incidents. The lab required two clear observations below 80% of the threshold to recover.

## Results

Each row scores the same 120 incidents once. Counts of false openings are for a single series before notification grouping. A fresh opening within the labeled interval earns one match. A late, early or duplicate opening gets no additional credit. Delay sums elapsed ticks to first detection for matches. Outside time is the number of ticks active outside labeled incidents. The illustrative cost assigns 10 units per miss, 1 per extra opening, 0.2 per tick of delay and 0.1 per tick active outside an incident.

| Rise in points | Consecutive ticks | Matched | Missed | False openings | Delay | Outside time | Cost |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 119 | 1 | 127 | 1 | 393 | 176.5 |
| 4 | 1 | 99 | 21 | 80 | 16 | 262 | 319.4 |
| 6 | 1 | 90 | 30 | 20 | 0 | 134 | 333.4 |
| 8 | 1 | 88 | 32 | 0 | 5 | 92 | 330.2 |
| 2 | 2 | 80 | 40 | 1 | 95 | 92 | 429.2 |
| 4 | 2 | 61 | 59 | 0 | 67 | 66 | 610.0 |
| 6 | 2 | 60 | 60 | 0 | 66 | 64 | 619.6 |
| 8 | 2 | 58 | 62 | 0 | 78 | 62 | 641.8 |
| 2 | 3 | 76 | 44 | 0 | 167 | 86 | 482.0 |
| 4 | 3 | 60 | 60 | 0 | 126 | 66 | 631.8 |
| 6 | 3 | 60 | 60 | 0 | 126 | 64 | 631.6 |
| 8 | 3 | 52 | 68 | 0 | 119 | 54 | 709.2 |

Waiting for a second observation can prevent a noisy page at the expense of missing short failures. If the cost of a single missed failure is especially high, define independent checks such as missing order IDs or a currency mismatch. Hold a private release on a critical breach. For monitoring, [a separate urgent rule](hybrid.md) recovered many large short failures, but weak single-window failures remained undetected. That follow-up regenerates this seed for part of its analysis. Those overlapping cases are not additional trials.

## Check the evidence

The [timed log](results/soak.log) came from the initial Rust build. An [immediate replay](results/soak-replay.log) used the final implementation, which includes additional coverage counters and tracks supported valid-value references separately. All 48 policy-hour scores matched on every shared field. The cumulative duplicate and missing-window counts matched in each hour. This checks one workload only. Times and extra fields naturally differ.

```sh
cargo run --locked --release --example soak
# To rerun the four-hour clock-paced version
cargo run --locked --release --example soak -- --live
```

The [late-delivery lab](delays.md) tested a different generator with delayed partition batches. The [retail replay](retail.md) measures controlled edits on historical purchases. None identifies the prevalence or severity of actual production incidents. Before deciding what should reach a person, test the [actual routing policy](alerts.md) on a later adjudicated period and manually review a sample of quiet windows.
