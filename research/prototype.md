# Prototype boundary

One series per Rust process invocation. A series is one field, dataset, population, window cadence, and profile version. Operators assign a new series identifier whenever those semantics change. This is a local replay tool. It has no notification sink.

A policy JSON example follows.

```json
{
  "series":"invoices.lines.price.v1",
  "layout":{"column":"price","cuts":[0,1,2,5,10,100]},
  "train":8, "min_rows":200, "period":7,
  "open_after":2, "close_after":2,
  "rules":[
    {"signal":"shape","threshold":0.12,"action":"review"},
    {"signal":"nulls","threshold":0.05,"action":"incident"},
    {"signal":"invalid","threshold":0.02,"action":"incident"},
    {"signal":"volume","threshold":0.6,"action":"review"},
    {"signal":"tail","threshold":0.1,"action":"incident"}
  ]
}
```

A final aggregate input line for `sketchy replay policy.json` follows. One JSON object per line on stdin, increasing integer tick. Tick modulo period determines the seasonal slot. A tick is a scheduled nonoverlapping window in an agreed calendar. If an upstream producer has no complete observation, emit complete false with zero counters or skip the tick. Gaps interrupt runs. To represent a confirmed empty window emit complete true and zero counters. Layout and series must agree exactly with the policy.

```json
{"series":"invoices.lines.price.v1","layout":{"column":"price","cuts":[0,1,2,5,10,100]},"tick":0,"complete":true,"bins":[0,50,50,50,50,30,2],"nulls":1,"invalid":0}
```

Numeric bin index is the number of cuts less than or equal to the value. The first bin is strictly below the first cut. The last bin includes the last cut. Only finite numeric values enter bins. Other non-null values count as invalid. Alternative categorical layout `{"column":"country","levels":["UK","DE"]}` uses exact strings in specified order with one final OTHER bin. Empty CSV field denotes null. All counts are nonnegative integers. Each row contributes exactly once, so row count is the sum of bins, nulls and invalid. SQL and stream producers must enforce row accounting independently. Do not forward raw rows with a profile.

Commands for the Rust prototype

- `sketchy profile policy.json TICK file.csv` produces one complete aggregate.
- `sketchy compare policy.json reference.csv current.csv` reports descriptive evidence only.
- `sketchy replay policy.json < windows.jsonl` emits decisions and evidence as JSON Lines.

## Rust surfaces

Public library types `sketchy::{Policy,Layout,Window,Counts,Monitor,Evidence,Decision}` serialize to JSON with serde (Decision and Evidence are output-only). See src/lib.rs and src/monitor.rs. Policy::validate(&self) and Layout::validate(&self) return anyhow::Result<()>. Monitor::new(policy: Policy) -> anyhow::Result<Self>, Monitor::observe(&mut self, window: Window) -> anyhow::Result<Decision>. Decision exposes pub tick: u64, pub status: String, pub incident: bool, pub transition: Option<String> ("opened" or "resolved"), pub evidence: Option<Evidence>, and pub signals: Vec<Reading>. Policy fields have the names above. Signal names in Rust are Shape, Nulls, Invalid, Volume, Tail, Action variants Review and Incident. Evidence.nulls, invalid and tail are signed increases in proportions, volume is signed fractional change vs mean reference rows. Shape is an unsigned discrepancy. Only volume takes absolute value for thresholding. A rule fires at or above its threshold. Counts are pooled over the first train complete, sufficiently supported windows per seasonal slot, then frozen independently by type of support. An incident opens after open_after consecutive breaches of the same incident rule, closes after close_after consecutive supported windows below 80% of its threshold. Missing evidence interrupts both streaks. Review rules surface evidence only. The implementation is subject to testing and revision.

## Final implementation notes

Both the MCP and HTTP [catalog](api.md) and the [CLI](../src/main.rs) use the Rust library. The implementation now includes the original replay design plus the following refinements.

- `describe` suggests a numeric layout from an approved CSV sample. It sorts all finite numeric observations in memory. Review tied quantiles, business thresholds, currency and precision, then freeze cuts for both sides. Numeric parsing uses finite binary64. Inline CSV is UTF-8 with a header. Empty fields denote null. A standalone blank line is skipped by the CSV parser, so emit a single empty field as `""`. SQL empty strings are a distinct value. Normalize upstream and check row counts against an independent manifest.
- Total-row rules train on the first `train` complete windows per slot with at least `min_rows` rows. Shape and tail separately require `min_rows` valid values. A tick that finishes one reference cannot evaluate itself under that reference. The output includes `learning`, row-reference progress `trained` and conditional-reference progress `valid_trained`. If the frozen counts differ, use `evidence.distribution_reference` for shape and tail. Recovery requires supported observations for each affected rule.
- `shape` is the largest absolute difference in empirical cumulative mass strictly below a numeric cut, or half the sum of absolute bin-share differences for a categorical layout. Both condition on valid values. `largest_change` identifies a signed contrast in percentage points. For categorical data the largest individual contrast can be smaller than total variation. Within-bin movements and changes inside OTHER can be invisible.
- `tail` measures the change in the share of valid values at or above the final numeric cut. `nulls` and `invalid` measure changes as fractions of all rows. Rule thresholds use fractions, so 0.02 means two percentage points. `volume` is fractional change from average reference rows, tested in either direction. Empty windows give a volume change of −1 against a positive reference and undefined rate and shape values. Support gates still apply even when descriptive evidence is available.
- `urgent_threshold` is an optional higher incident threshold that bypasses persistence. Review-only signals cannot activate incidents. Each signal emits its own `opened`, `escalated` or `resolved` transition. The first urgent crossing in an already open rule escalates once. Top-level transitions group the series. Read `incident` separately from the current measurement's `status`. A normal observation can occur while an incident is still recovering.
- `calibrate` compares equal training contracts, needs some scored incident and background exposure, and disqualifies labeled training contamination. Labels optionally carry a `signal`. This is a conservative series-opening score. A second fault while another remains open receives no fresh credit. Use a separate held-out evaluation, inspect unavailable windows and stale active time, and require owner-specific exposure before rollout.
- `stream POLICY PARTITIONS EXPECTED_TICKS` detects even a complete-looking truncated suffix. Capture output to a staging file and consume only after clean exit. With no expected count the consumer can detect partially closed windows but cannot infer a missing entire suffix. For direct Kafka replay see the [adapter](kafka.md).
