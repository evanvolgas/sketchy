# Which change did we miss?

A distribution can look fine while the data is wrong. These examples use Rust, `jq` and made-up data. All the results on this page are **advisory**. They never block a draft, update a baseline or page an owner.

Run the blocks in one Bash or zsh session from the repository root. Enable `pipefail` so a JSON formatter cannot hide a failed check. The quiet audit uses OpenSSL to generate an independent seed.

```sh
set -o pipefail
cargo build --locked --release
sk=./target/release/sketchy
```

## Did the payment methods add up?

A $56 order shows $26 on a card. A job dropped the $30 gift card. The total is still $56.

```sh
jq -n '{
  history: [range(80) as $i |
    {card: ($i%17), gift: ($i%11), coupon: ($i%5), bank: ($i%7)} |
    . + {total: (.card + .gift + .coupon + .bank)}],
  current: [{card:26, gift:0, coupon:0, bank:0, total:56}]
}' | "$sk" call relationships |
  jq '{status, affected_rows, broken: [.suggestions[] | select(.violations > 0)]}'
```

Expect one affected row. Read the last column of a sum or product as the result. Here the draft broke `bank + card + coupon + gift = total`. The response gives row offsets starting at zero, without returning cell values.

Sketchy proposes rules on the first half of trusted history and tries to disprove them on the second half. Candidates include sums of two to four terms, products of two, ordering, paired nulls and repeated category mappings. Use integer units such as cents. Supply 64–8,192 ordered history rows and 1–8,192 draft rows with the same 2–16 columns, at most 131,072 cells altogether. Use the CLI for sensitive inputs.

A result of `no_exceptions` covers only the rules that survived validation. History can preserve a retired assignment or reject a legitimate migration. Check a current catalog when the allowed values change. An unseen mapping key gives no support for that direction. Another rule may still flag the row. Check `incomplete` and `unsupported` even on a review. `offset` and `limit` page the suggestions, with broken rules first. Review a rule with its owner before making it a required check. Swapping two equally priced orders can satisfy every arithmetic rule. [Compare their keys](release.md#reconcile-by-key) when assignments matter.

### Which column is the key?

If a small sample pairs each country with a different currency, both directions fit. A new country using an existing currency can break the reverse rule. History alone cannot tell you which direction matters.

```sh
jq -n '{
  history:[range(80) as $i | if $i%2==0 then
    {country:"US",currency:"USD"} else {country:"GB",currency:"GBP"} end],
  current:[{country:"EC",currency:"USD"}],
  mapping_directions:[["country","currency"]]
}' | "$sk" call relationships | jq '{status, unverified_directions, suggestions}'
```

This toy policy asks whether a country predicts the currency. The new country is unsupported, so expect `inconclusive`. Change EC to GB to see a contradiction. Without a direction, Sketchy tests both and can request review of the reverse mapping. Declare a direction only when the owner can rule out the reverse requirement. Other pairs are still explored. Check `unverified_directions` for requested mappings that could not be learned or validated.

## Do ordinary numbers look unusual together?

Suppose orders range from 90 to 110 and units from 180 to 220. A day with 100 orders and 180 units is within both ranges. It is unusual if each order normally contains two units.

```sh
pca=$(jq -n '{
  series: "retail",
  history: [range(80) as $t | (90 + $t%21) as $n |
    {tick:$t, values:{orders:$n, units:(2*$n)}}]
}' | "$sk" call pca_fit)
printf '%s\n' "$pca" | jq '{status, blockers, training_ticks, calibration_ticks, min_p_value}'
if printf '%s\n' "$pca" | jq -e '.status=="shadow" and .model!=null' >/dev/null; then
  printf '%s\n' "$pca" | jq '{series, model, windows:[
    {tick:80, values:{orders:100, units:200}},
    {tick:81, values:{orders:100, units:180}}
  ]}' | "$sk" call pca_score |
    jq -c '.decisions[] | {tick, status, p_value, dominant}'
fi
```

The first day is `within_limits`. The second requests `review`. Principal component analysis (PCA) learns directions in which measurements usually move together. Sketchy checks travel along those directions and departures from them. If many directions matter, the automatic model also checks individual extremes. Contributions can point to related measurements. They cannot identify the cause.

Use 2–32 aligned measurements over at most 4,096 consecutive trusted windows and 100,000 total cells. At least 80 windows must match the selected context. The first half of those windows fits the model and needs at least twice as many windows as measurements. The next quarter sets a cutoff from observed scores. The final quarter reports how often it would have flagged. An `insufficient` fit returns blockers and no model. Keep the returned model intact. Score only later windows in the same units, in small batches for MCP and HTTP.

For longer batches add `compact:true` to `pca_score`. The `review` summary counts every flag, groups adjacent flags and shows the five latest runs plus the strongest score across all runs. A single spike counts immediately. Gaps split runs. `unscored_between` counts skipped ticks, which can be intentional with contexts. A run may include several unrelated failures. Counts apply only to this batch. When older runs are omitted, `flags_in_input_order` has one character per supplied window. A `1` marks a review. Use the corresponding input tick, especially across gaps. For contributions, send the ticks of interest again under the same model with `compact` omitted.

**A review rate is different from an interruption budget.** Even a 1% review rule can return more than seven findings in 720 clean hours. Measure the workload on later windows, including long quiet stretches. Requiring two breaches before recording anything can hide an entire one-hour outage. Keep first-window evidence and [test routing separately](../examples/README.md#would-the-winner-miss-a-shorter-incident).

**Rates depend on sample size.** Ten purchases out of 100 and 1,000 out of 10,000 both give 10%. The first rate is noisier. To separate known conditions, set `context` on every history row and select a matching top-level `context` on `pca_fit`. Use that same label on future rows. Choose labels before inspecting scores, verify both ends of any size band and monitor volume separately. The caller owns the labels. The model does no automatic seasonal adjustment.

## Did embeddings collapse?

The four reference vectors point in different directions. The draft repeats the same unit vector four times. Their lengths never change.

```sh
fit=$(echo '{"space":{"model":"demo-v1","preprocessing":"unit-v1","dimensions":2},
  "vectors":[[1,0],[0,1],[-1,0],[0,-1]]}' | "$sk" call embedding_fit)
draft=$(printf '%s\n' "$fit" | jq '{layout, space:.layout.space,
  vectors:[[1,0],[1,0],[1,0],[1,0]]}' | "$sk" call embedding_profile)
jq -n --argjson f "$fit" --argjson d "$draft" \
  '{layout:$f.layout, reference:$f.reference, current:$d}' |
  "$sk" call embedding_compare | jq '{direction_support, scores, context}'
```

Expect `norm_ks` of 0 and `centroid_l2` of 1. Sketchy counts zero vectors, bins lengths and projects unit vectors onto 32 seeded directions by default. It also measures concentration and how often pairs fall in the same bins. All-zero or nearly empty batches can make directional scores unavailable. Check `direction_support` before interpreting the result. If zero vectors are forbidden, enforce that independently.

For larger inputs keep one numeric array per JSONL line. Use `sketchy embedding-fit OPTIONS.json FILE.jsonl` and `sketchy embedding-profile OPTIONS.json < FILE.jsonl`. Options are the corresponding tool arguments without `vectors`. Fitting samples a bounded reservoir for bin boundaries, then rereads the same file to count the full reference. Profiling needs one pass. To merge partitions, give each input a unique `shard_id` and submit `layout`, `space`, `shards` and `disjoint:true` to `embedding_profile`. Verify non-overlap in the source.

Keep the same encoder revision and preprocessing. A fixed projection bank can miss changes inside bins, in unmeasured directions or in how projected values move together. A second seed may expose some misses. Unordered summaries cannot detect reassignment to different IDs. Protect summaries as well as raw vectors, especially for small groups.

## How many measurements should trigger one review?

```sh
jq -n '{
  history:[range(39) as $t | {tick:$t, context:"weekday",
    scores:{norm_ks:($t%7/100), centroid_l2:($t%11/100)}}],
  current:{tick:39, context:"weekday", scores:{norm_ks:0, centroid_l2:1}}
}' | "$sk" call drift_panel |
  jq '{status, p_value, matched_ticks, drivers}'
```

Expect one review at `p_value: 0.025`. The panel ranks each measurement against matching windows including the current one. It looks for a single spike and for several unusual readings together. It ranks the combined choice again so both ways of triggering a review count toward a single test. The drivers help investigation. They do not each receive a separate verdict.

Supply the same preselected, larger-is-worse measurements each time. For embeddings, use `scores` and `context` from each real comparison with the same reference. The context binds the layout, reference and current row count. A missing score in the matching group, fewer than 19 clean matches or too few matches for the requested level gives `abstain`. Treat this as missing evidence. Ties can limit resolution even with plenty of history.

Both PCA and the panel default to an experimental `alpha` of 0.05. The rank is a measure of unusualness under comparable, exchangeable clean windows. **A p-value of 0.025 does not mean a 97.5% chance of bad data.** A 1% level needs at least 99 calibration observations. Try adding `alpha: 0.01` next to `series` in the 80-day PCA example. Only 20 of those days calibrate the scores, so the fit stops with `insufficient_calibration_resolution`. Repeated tests, changing regimes and correlations over time can produce bursts of reviews. [Replay the interruption policy](../examples/README.md#decide-when-to-interrupt-someone) and audit a sample of quiet windows too.

## How many problems could be hiding in quiet periods?

Checking only flagged windows cannot tell you what the detector missed. Freeze one complete timeline, draw a random sample of quiet ticks, and have an independent reviewer check them against source records. Define what counts as harmful first.

Each character in `outcomes` represents one scheduled tick starting at `first_tick`. Use `0` for quiet, `1` for review and `?` for unscored. Restore any missing ticks before using a compact PCA flag string. The example has 100 quiet ticks, 50 marked for review and 50 unscored.

```sh
frame=$(jq -n '{series:"orders", policy_id:"model-and-snapshot-42", first_tick:10,
  outcomes:("01?0"*50), sample_size:10}')
plan=$(printf '%s\n' "$frame" | "$sk" call quiet_audit)
printf '%s\n' "$plan" | jq '{quiet, unscored, if_none_found_upper_95}'

draw=$(printf '%s\n' "$frame" | jq --arg pin "$(printf '%s\n' "$plan" | jq -er .plan_id)" \
  --arg seed "$(openssl rand -hex 32)" '.draw={plan_id:$pin, seed:$seed}')
sample=$(printf '%s\n' "$draw" | "$sk" call quiet_audit)
printf '%s\n' "$sample" | jq '{sample_id, ticks}'
```

Fix the timeline and sample size before generating the seed. Record the plan, draw and sample in a protected store. The server retains nothing. Replaying the same request reproduces the sample. Choosing another seed after seeing the results invalidates the inference.

For this rehearsal only, assume the first sampled tick was harmful and all nine others were independently cleared.

```sh
printf '%s\n' "$draw" | jq --argjson s "$sample" \
  '.review={sample_id:$s.sample_id, harmful:$s.ticks[:1], cleared:$s.ticks[1:]}' |
  "$sk" call quiet_audit | jq '{status, harmful, pending, upper_95}'
```

Expect one confirmed miss and a **one-sided 95% upper confidence bound of 38** harmful ticks among the 100 quiet ones. Even zero misses in this sample would give an upper bound of 24. These bounds concern this fixed population. They say nothing about the 50 unscored ticks, recall across distinct incidents or future behavior.

Use up to 100,000 scheduled ticks and sample up to 2,048 quiet ones. Sketchy samples without replacement by seeded priority. It inverts the [hypergeometric lower tail](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/Hypergeometric.html), retaining the largest count with tail probability at least 0.05, including a conservative numerical margin of 1e−10 in probability. At a very close boundary this can allow one additional possible miss. This assumes a single unbiased draw and accurate labels. Omit unknowns from both lists. An incomplete review gives the range still possible and withholds `upper_95`. The planning number `if_none_found_upper_95` assumes every sampled tick clears.

### What if the missing scores hide more failures?

Add `unscored_sample_size` to the plan to audit the whole schedule. Review every flagged tick. Draw separately from the quiet and unscored groups. Keep the same definition of harm across all three groups, including data discarded before scoring. Preserve a row in the schedule for every expected tick. An omitted tick has no chance of being sampled.

Here 100 quiet ticks come first, followed by 50 unscored ticks and four flags. The sample contains ten ticks from each of the first two groups. For this exercise assume the first sampled tick in each group was harmful. Of the four flags, two were real problems.

```sh
all=$(jq -n '{series:"orders", policy_id:"closeout-43", first_tick:1,
  outcomes:(("0"*100)+("?"*50)+"1111"), sample_size:10, unscored_sample_size:10}')
id=$(printf '%s\n' "$all" | "$sk" call quiet_audit | jq -er .plan_id)
draw=$(printf '%s\n' "$all" | jq --arg id "$id" --arg seed "$(openssl rand -hex 32)" \
  '.draw={plan_id:$id,seed:$seed}')
sample=$(printf '%s\n' "$draw" | "$sk" call quiet_audit)
printf '%s\n' "$draw" | jq --argjson s "$sample" '
  [$s.ticks[0],$s.ticks[10]] as $bad |
  .review={sample_id:$s.sample_id,harmful:$bad,cleared:($s.ticks-$bad),flagged_labels:"1010"}' |
  "$sk" call quiet_audit |
  jq '{status, precision, missed_estimate, missed_upper_95, recall_lower_95}'
```

Half the flags were harmful, so precision is 50%. The sampled quiet miss represents 10 ticks. The unscored miss represents 5. The [weighted estimate](https://pages.stat.wisc.edu/~wahba/ftp1/copss13.pdf#page=439) is **15 missed harmful ticks**. With this little evidence the 95% upper bound is 62. Two true flags give a lower bound of 2 / (2 + 62), or **3.125%**, on the fraction of harmful ticks flagged. These numbers describe this fixed timeline. Multiple ticks may belong to one incident.

* Use a positive sample size for each nonempty group and zero for an empty group. Draw 1–2,048 ticks total. `ticks` combines both samples in chronological order. `flagged_labels` follows only the flagged ticks, in order. Use `1` for harmful, `0` for cleared and `?` for unknown.
* `pending` and `pending_flagged` must both reach zero before estimates appear. Undefined ratios return null. Sampling weights correct for different sampling rates. They cannot fix inaccurate labels or a missing population.
* Sketchy adds simultaneous upper bounds on missed counts. It [splits the 5% error allowance](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm) across groups sampled only in part. Fully reviewed groups contribute their exact counts. Even an upper bound of zero can miss a hidden error when the sample excludes some ticks. Repeated draws or stopping once a result looks acceptable invalidate the stated coverage.
