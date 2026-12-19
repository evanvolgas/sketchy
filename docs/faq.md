# Frequently asked questions

[Overview](../README.md) · [Runnable examples](../examples/README.md) · [MCP and HTTP](api.md)

## What do I give Sketchy, and what comes back?

- With **two CSVs**, pick a column and meaningful boundaries. [Compare](../examples/README.md#compare-your-own-files) returns counts and the largest shift. It gives no publication verdict.
- With **many completed batches**, [learn](learning.md) can suggest rules and a historical baseline. Score the next batch to see which signals crossed their limits.
- With **a draft to publish**, supply its identity, expected counts, rules and measured results. [Audit](how-it-works.md) returns a verdict and explains it.

These are separate jobs. You can use any of them on its own.

## Where do the check results come from?

A collector or your pipeline measures them. For example, your job might count payments pointing to missing orders. If it sends a count of zero, Sketchy evaluates zero. It cannot tell whether the query covered every payment. [See the actual query and the consequence of leaving the result out](how-it-works.md#why-the-release-is-rejected).

## What does Sketchy do with a warning?

A warning can accompany a pass. For example, the orders policy treats a 16-point price shift as worth reviewing. With `hold_on_review: true`, that same breach would hold the draft. Confirmed violations take priority over holds. A notification requires a separate decision about urgency and reader impact.

## Do I have to set thresholds?

You can use [learn](learning.md) to propose them. Sketchy estimates normal variation, looks for repeating cycles and tries different thresholds against history and synthetic failures. You choose which failures matter and how many distractions you can afford. The result runs in shadow mode. Its baseline stays fixed until you refit. You can also supply a manual policy or use `calibrate` to compare your own candidates.

## What happens when a batch gets retried?

A [local watch](learning.md#keep-the-checkpoint-between-jobs) stores the checkpoint and decisions together. Repeating an identical tick returns no new opening. Changing a stored tick rejects the entire batch. You can read back earlier decisions and score a reviewed interval across batches. If you call `shadow` directly, your job must store the checkpoint and handle retries.

## Can a failure teach Sketchy the wrong limit?

Yes. A broken training period can become the baseline. A failure in later, unreviewed data can also raise a proposed limit. Inspect `review_hint` if present and verify quiet windows too. Stay in shadow mode until you have evidence on new data. Neither a fit nor a hint changes your publishing rules.

## Does drift mean the data is wrong?

A sale can shift the entire price distribution. Two swapped prices can leave it unchanged. Compare equivalent periods, such as Mondays with previous Mondays, and check business rules separately. When an amount must be correct for each order, reconcile by key against an independent source. If both sources inherit the same error, that check can miss it too.

## What slipped through in the retail data?

We took July 29 through August 4, 2011 from the full workbook of Daqing Chen’s [Online Retail](https://archive.ics.uci.edu/dataset/352/online%2Bretail) data ([UCI, CC BY 4.0](https://doi.org/10.24432/C5BW33)) and simulated a date error. The bundled CSVs are shorter excerpts. Moving all 1,131 lines from July 29, 2011 to July 30 preserved all 8,370 lines and every price in the week. An [independent count for each day](release.md#did-every-store-deliver) caught it.

Swapping one line between two active dates preserved even those counts. [Checking each line’s assigned date](release.md#reconcile-by-key) against its original date caught both mistakes. We used synthetic line IDs for the exercise. In production you need stable source keys. If the reference copies the same date error, both drafts can still pass.

## Can the replica and the backup both be wrong?

Yes. They can faithfully preserve a mistake in the source. [Compare the three exports](snapshots.md) at the same transaction boundary. If you have an independent ledger, include its expected content digest too. A matching replication position alone cannot tell you which values survived.

[Try the 999-line retail example](snapshots.md#try-a-price-shift-that-no-histogram-can-catch). It moves every price one line, leaving every percentile unchanged. Comparing by stable line ID finds 740 wrong prices.

## Does Sketchy assume a normal distribution?

No. For numeric values, it counts how many fall below each configured boundary and reports the largest difference in shares. For categories, it compares the shares across groups. Nulls and invalid values are counted separately. Select boundaries using a trusted reference, then keep them fixed across both windows.

## Does it learn how fields move together?

Yes. [PCA](diagnostics.md#do-ordinary-numbers-look-unusual-together) fits numeric summaries from comparable historical windows. You choose how rare an observation must be to request review. For exact row rules, `relationships` looks for patterns such as four payment methods adding to a total. An owner decides which suggestions become requirements. Neither method can infer whether the underlying records were assigned to the right person.

## Can it monitor embeddings?

Yes. [Embedding summaries](diagnostics.md#did-embeddings-collapse) compare lengths and directions on a fixed layout. Use `drift_panel` to combine scores into one review against similar clean windows. Check for zero vectors, changes in encoder versions and duplicate IDs separately. A quiet distribution cannot establish retrieval quality.

## Is it approximate? How much data moves?

The counts are exact for the rows supplied. A histogram loses detail inside a bucket. [Shape checks](../examples/README.md#find-a-change-hidden-inside-a-bucket) bound how large a hidden change could be and suggest where to count again. Those bounds describe the observed rows. They do not measure sampling uncertainty.

A warehouse query can return just counts per bucket, though computing them may still scan the table. The [PostgreSQL pilot](../integrations/pilot/README.md) also reads draft rows to identify the audited version and caps drafts at 100,000 rows. The local `describe` command sorts its sample in memory.

## What false-positive and false-negative rates should I expect?

There is no validated production rate yet. Start in shadow mode and record missed incidents, false holds, unnecessary pages and time to detection separately. Include promotions, holidays, late inputs and known failures. [Sample quiet and unscored periods](diagnostics.md#what-if-the-missing-scores-hide-more-failures) to look for misses. [Review a rolling budget across jobs](learning.md#can-the-average-hide-a-burst-of-alerts) to catch bursts that a monthly average hides.

Use `calibrate` to compare detection policies. It treats time outside labeled incidents as clean. Use `route_backtest` to compare notification policies. It requires full label coverage to choose one. Set a hard budget for misses, then compare interruption cost and delay. Set [a holdout](../examples/README.md#would-the-winner-miss-a-shorter-incident) to test the winner on a later period that played no role in selection.

## Why does a sample give a lower bound on recall?

Imagine 2,000 scheduled checks. Of 880 scored checks, 70 had real problems and Sketchy flagged 57 of them. The remaining 1,120 checks never ran. If 56 of those had problems too, the detector caught **57 of 126 problems (45.2%)**. Looking only at scored checks would suggest 81.4%.

Suppose you review all scored checks and a random 56 of the 1,120 missing ones. Each problem found in the sample represents 20. Across all possible draws this estimates the correct total on average. But dividing 57 by the estimated total gives an average of **48.3%**. With just 11 sampled it rises to **59.2%**. Draws that find nothing can make a weak detector look excellent.

The [schedule audit](diagnostics.md#what-if-the-missing-scores-hide-more-failures) reports an estimated missed count and a one-sided 95% lower bound on recall. Check how many misses even a clean sample could leave open before committing review time.

## Can one open incident hide another failure?

Yes. Suppose missing prices open an incident on Monday. On Tuesday only 300 of the usual 1,100 orders arrive. The volume rule can open while the first incident is still active. Sketchy records the new symptom but counts Tuesday as a missed failure if it needed its own alert.

In a [reviewed replay](learning.md#score-the-next-day), look for `first_rule_opening` with a null `detected_at`. Check `background_active_ticks` alongside new openings. A low opening count can mean one incident stayed open. Keep independently required checks on the draft even during a sale or an existing incident.

## How can I reduce noise without delaying a severe alert?

For daily data, `period: 7` compares the same weekday. Use `min_rows` for distribution and rate checks. Volume still detects a [confirmed empty delivery](learning.md#would-an-empty-day-open-the-same-incident). For a noisy signal, set `open_after` to require repeated breaches and `close_after` to require sustained recovery. An `urgent_threshold` can open an incident on the first supported observation. In the [retail policy](../examples/price.json), a 5 percentage point increase in missing values requires two breaches, while a 25 point jump opens immediately. These are example settings.

## Why is an incident still open when the status says within limits?

`status` describes this reading. `incident` remembers earlier readings. An active rule needs `close_after` consecutive supported readings below 80% of its effective threshold to clear. For a 5 percentage point rule, a reading of 4.5 points resets the recovery streak. Two readings at 3 points clear it if `close_after` is two. The incident stays open until every active rule clears. [Notification routing](../examples/README.md#decide-when-to-interrupt-someone) is a separate decision.

## Why would a rejected draft stay quiet?

Readers may still have a good release and the team may have time to fix the draft. The [alert preview](../examples/README.md#decide-when-to-interrupt-someone) can notify the owner on rejection and propose a page at the freshness deadline or immediately on confirmed reader harm. Recovery requires a visible healthy publication. Your scheduler must report missing runs.

Sketchy sends no notifications. The optional [SQLite journal](api.md#alert-journal) records proposed events and deduplicates identical retries. Your delivery system owns messages and acknowledgements.

## Can I publish if dbt passed or the API returned HTTP 200?

A successful dbt run covers the tests and data it saw. A successful API response means the calculation finished. Require a passing audit for the exact sealed draft. Stop on missing evidence, an error, a hold or a rejection. The [publisher](../integrations/postgres/README.md) must recheck the approved policy, draft identity and current base atomically. A changed draft needs a new audit.

## Does a receipt prove who approved the release?

No. The [release fingerprint](release.md#is-the-check-independent) lets you check whether a replay reproduces the evidence you retained. Your job must authenticate and protect the original. The [PostgreSQL example](../integrations/postgres/README.md#who-approved-the-release) also records the four database logins involved and requires them to differ at publication. Shared credentials and administrator access remain trust boundaries.

## Is this a database plugin? Can it monitor Kafka continuously?

Sketchy runs as a separate process or a Rust library. [Backend support](../README.md#connect-a-pipeline-or-agent) varies. Most warehouses need a separate read-only query runner. The [stream example](../examples/README.md#replay-a-stream) handles partition summaries and watermarks over a finite run. A [local watch](learning.md#resume-a-partitioned-stream) can persist unfinished windows and logical offsets across restarts. Your processor still owns broker connections, physical offsets, deadlines and acknowledgements.

## Where does my data go?

The CLI runs locally. The HTTP server listens on loopback without authentication. Other processes on the machine can call it. MCP uses standard input and output, and your client may send tool data to a model or keep it in a transcript. Prefer aggregate counts, protect small groups and keep credentials in the collection job. Neither server executes SQL or publishes data.
