# Can urgent escalation recover short incidents at an acceptable cost?

## Protocol fixed before the follow-up

The first hour of the [soak experiment](../examples/soak.rs) motivated this question. A 2 percentage point null-rate increase with one observation caught all 30 injections and generated 31 false openings. Requiring two consecutive observations at that threshold missed all ten one-tick incidents but produced no false openings. We chose four policies before evaluating the remaining hours. The follow-up does not read any live or dry-run files.

| Name | Ordinary null increase | Consecutive ticks required | Immediate opening |
|---|---:|---:|---:|
| once | 2 points | 1 | — |
| twice | 2 points | 2 | — |
| urgent6 | 2 points | 2 | 6 points |
| urgent8 | 2 points | 2 | 8 points |

The primary comparison is urgent6 against both simple policies. Urgent8 is a prespecified, more conservative alternative. All other settings follow the soak experiment, including a seasonal reference with 12 training observations per slot, two-tick recovery below 80% of the ordinary threshold and a review-only shape rule. Every simulated hour starts a fresh detector. The random stream continues across hours. One tick represents one second in the original lab. No real-time waiting is used here.

Use simulated hours 2–4 of seed 311421 for a chronological comparison. The original hour is a reproduction check only. For sensitivity, generate four hours each from 16 new seeds, then run a more confounded version where the larger corruptions add 5.5 points instead of 9.5 and benign spikes add 7 points instead of 5. Smaller corruptions still add 3 points. Seeds are the first 16 nonzero multiples of 0x9e3779b97f4a7c15 modulo 2⁶⁴. This is simulated variation within a fixed model of traffic, never real-world validation.

Count a fresh opening inside each injected interval as a match at most once. Openings on other ticks and repeated openings during the same injection cost attention. Report total misses, misses by duration, false openings, active ticks outside incidents and delay to first detection. Use the original illustrative cost of 10 per miss, 1 per false opening, 0.2 per tick of detection delay and 0.1 per active tick outside an incident. Review flags are measured separately. These policy variants change opening behavior only, so a stream of raw review flags should have the same volume in all four arms.

## Result

**Keep separate urgent and persistent rules, and check whether severity actually separates harm from benign activity.** Urgency recovered large one-tick failures the ordinary two-tick rule could never catch on its own. The override missed every weak one-tick fault across the 16 new runs. It also became very noisy when benign excursions were larger than harmful ones.

Reproduce with `cargo run --locked --release --example hybrid`. The [Rust experiment](../examples/hybrid.rs) independently generates the soak windows, advancing through the same partition shuffles and delivery draws. It directly applies the oracle total for complete windows and zero counts for incomplete windows. It tests [decision logic](../src/monitor.rs) and [incident scoring](../src/calibration.rs), without measuring broker behavior, timer lag or throughput. First-hour parity included 3,034 duplicate deliveries and 47 incomplete windows. The two ordinary policies reproduced the observed misses and false openings. Hours 2–4 are a **simulation** using the same seed as the clock-paced run. They must never be added to that run as extra independent observations.

### Original seed, hours 2–4

There were 90 events, including 30 one-tick faults. Eight of those were weak. Each row scored the same candidate windows. All four rules surfaced 946 review ticks.

| Policy | Missed / 90 | One-tick misses / 30 | False openings | Sum of delay ticks | Active ticks outside faults | Cost |
|---|---:|---:|---:|---:|---:|---:|
| once | 1 | 0 | 96 | 1 | 299 | 136.1 |
| twice | 30 | 30 | 1 | 75 | 72 | 323.2 |
| urgent6 | 8 | 8 | 20 | 23 | 134 | 118.0 |
| urgent8 | 10 | 10 | 1 | 25 | 94 | 115.4 |

### Same generator, new seeds

The 64 simulated hours contained 1,920 events. Of the 640 one-tick faults, 160 were weak. Each arm had 20,274 review ticks. Both urgent overrides missed **160/160 weak one-tick faults**. Urgent6 missed six of the 480 stronger one-tick faults.

| Policy | Missed / 1,920 | One-tick misses / 640 | False openings | Sum of delay ticks | Active ticks outside faults | Cost |
|---|---:|---:|---:|---:|---:|---:|
| once | 39 | 27 | 2,090 | 35 | 6,366 | 3,123.6 |
| twice | 644 | 640 | 0 | 1,394 | 1,394 | 6,858.2 |
| urgent6 | 170 | 166 | 265 | 414 | 2,451 | 2,292.9 |
| urgent8 | 206 | 202 | 6 | 480 | 1,885 | 2,350.5 |

Urgent6 cost less than once in 16/16 runs and less than urgent8 in 11/16. Relative to urgent8 it recovered 36 more incidents for 259 extra false openings, 66 fewer delay ticks and 566 extra active ticks outside incidents. Its break-even miss cost against urgent8 in this scenario is (259 − 0.2 × 66 + 0.1 × 566) / 36 = 8.4 false openings. Against once that boundary is 16.34. These estimates depend on the *frequency* of incidents as well as severity. Thirty faults per hour was deliberately dense. Requiring at most one false opening per hour on average, for instance, would exclude urgent6 even though it had the lowest cost at the illustrative weights.

### More overlap between harmful and benign excursions

With the changed rates, the same 16 starting seeds and 1,920 scheduled faults produced 20,220 review ticks in each arm. Changing the null probability changes subsequent random draws, since a null skips a bin assignment. The populations in this table and the preceding one are therefore not identical row-by-row. Arms **within** each table use identical inputs.

| Policy | Missed / 1,920 | One-tick misses / 640 | False openings | Sum of delay ticks | Active ticks outside faults | Cost |
|---|---:|---:|---:|---:|---:|---:|
| once | 28 | 19 | 2,029 | 41 | 6,274 | 2,944.6 |
| twice | 646 | 640 | 1 | 1,399 | 1,417 | 6,882.5 |
| urgent6 | 523 | 517 | 1,218 | 1,120 | 4,043 | 7,076.3 |
| urgent8 | 645 | 639 | 308 | 1,398 | 2,047 | 7,242.3 |

Urgent6 now cost more than once in every run. A simple magnitude threshold treats a planned null spike as more urgent than a smaller failed join. Keep the source manifest, approved change context and independent business checks in the audit. In particular, a WAP candidate with demonstrably wrong units should be blocked on its first violation. A release should never have to publish a bad batch just to see if the next batch is also wrong. This experiment only measures monitor openings. It cannot estimate operator messages or healthy releases held, and a review should not itself be treated as a notification.

### Boundaries of the comparison

The synthetic failures all begin in the same seasonal slot and have a fixed cadence. Temporal matches are credited even when an unrelated fluctuation contributes to a crossing. An existing incident does not earn another hit while it remains open. Costs charge recovery time outside the injection and only charge delay on matches. Shapes are review-only. All choices besides the explicitly varied thresholds and synthetic rates are fixed. Use actual adjudicated history and report per-owner false openings, stale active time, unobserved intervals and misses by failure class before enabling automatic escalation.
