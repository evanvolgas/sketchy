# Why would two passing tables fail together?

[Overview](../README.md) · [Examples](../examples/README.md) · [FAQ](faq.md)

Imagine you run an hourly sales report. At noon the report shows the last good data. At 1 pm your job finishes the next batch of orders and payments. How would you know if publishing this batch would leave a customer’s payment out?

The report matches each payment to its order using an inner join. If the order is missing, the report drops the payment. **Both tables can have exactly the right number of rows and still produce the wrong report.**

Sketchy gives your job a decision before it replaces the report. You can follow this entire example on paper. To run the optional commands, use Bash or zsh from the repository root with Rust, a C toolchain and `jq`. The last exercise also uses `sqlite3`.

## Where Sketchy fits

| Step | Who acts | What happens |
|---|---|---|
| Write | Your data job | Build both tables somewhere private. Keep readers on the last good version. Give the draft a version that identifies its exact contents. |
| Collect | Your job or a collector | Count prices in each range. Check which payments have an order. Record which version the counts came from. |
| Audit | Sketchy | Compare the measurements to history and requirements. Return a decision and the reasons behind it. |
| Publish | Your publisher | On a pass, verify the same data and approved rules are still current. Make both tables visible together. Otherwise leave the current report alone. |

This pattern is called **Write, Audit, Publish**. You can also run the audit alongside an existing job without giving it any control over publication.

## Why prices produce a warning

Suppose you suspect a pricing bug. Your job counts prices in three ranges. Sketchy calls that summary a **profile**. The counts in a profile are called **bins**.

| Orders | Under $5 | $5 to under $100 | $100 or more | Total |
|---|---:|---:|---:|---:|
| Earlier batch A | 750 | 240 | 10 | 1,000 |
| Earlier batch B | 770 | 220 | 10 | 1,000 |
| New draft | 600 | 390 | 10 | 1,000 |

Sketchy pools the earlier counts and compares the share below each boundary.

- **Below $5**, history has 1,520 out of 2,000 orders (76%). The draft has 600 out of 1,000 (60%). That is a drop of **16 percentage points**.
- **Below $100**, history and the draft both have 99%. The gap is zero.

The largest gap is 16 points. Sketchy calls this measurement `shape` and returns it as `0.16`. In this example the owner chose a 12-point review threshold and allowed publication during review. The price shift earns a warning. A promotion ending could explain it. The counts alone cannot establish the cause.

**Why might you also see 15 points?** The job is replacing an existing version of the same batch. In that published version, 75% of orders were under $5. The replacement comparison uses 75% versus 60%. The historical comparison uses 76% versus 60%. They answer different questions.

To see the calculation in the [orders audit](../examples/wap/audit.json), run these commands together.

```sh
set -o pipefail
cargo build --locked --release
sk=./target/release/sketchy
"$sk" call audit < examples/wap/audit.json | jq '
  .fields["price_usd.v1"] as $price |
  {verdict, warnings,
   history: $price.seasonal.evidence.largest_change,
   replacement: $price.replacement.largest_change}'
```

Look for `verdict: pass`, a warning, and `delta_pp` values of `-16` and `-15`. The sign tells you the share fell.

### How would Sketchy choose the threshold?

The 12-point limit above was chosen by a person. Two batches are enough to show the arithmetic. They give very little information about a normal week.

With a longer history, `learn` can find repeating patterns, compare limits and test the winner on later data. For example, if weekends are always quiet, a quiet Saturday may be entirely ordinary. You tell Sketchy how many interruptions you can afford and supply known failures when available. It also injects simulated failures to see what each rule misses.

The result is a proposal to test quietly, or a decision to abstain. You decide whether to adopt it. [Run the 140-day example and inspect the misses](learning.md#try-140-days-of-orders).

## Why the release is rejected

Now consider the order IDs. The SQLite exercise has orders numbered 1 through 1,000. Here are the four affected payments.

| Payment row | Order ID on the payment | Found in orders? |
|---|---:|---|
| 997 | 1,001 | No |
| 998 | 1,001 | No |
| 999 | 1,002 | No |
| 1,000 | 1,003 | No |

Two payments refer to the same absent order. That gives **four affected payments and three distinct missing order IDs**. The owner requires every payment to have an order. A single missing ID breaks that rule, even if every price looks normal.

In the [release request](../examples/wap/release.json), `limits` says what the owner allows. `checks` says what the job measured. The name `orphan_payment_keys` means distinct order IDs referenced by payments but absent from orders.

```json
{
  "limits": {"orphan_payment_keys": 0},
  "checks": {"orphan_payment_keys": 3}
}
```

These are two fields from the full request. A name such as `orphan_payment_keys` does **not** instruct Sketchy to look up missing orders. The job has to run that comparison. For example, this query counts the distinct missing IDs when order IDs are non-null and the tables already contain the intended batch.

```sql
SELECT COUNT(DISTINCT p.order_id) AS orphan_payment_keys
FROM payments AS p
LEFT JOIN orders AS o ON o.id = p.order_id
WHERE o.id IS NULL;
```

Include every order a payment could legitimately reference. If customers can pay yesterday’s invoices today, checking only today’s new orders creates false alarms. Check null IDs separately. An ID pointing to the wrong *existing* order also needs a [comparison against an independent ledger](release.md#reconcile-by-key).

## Change one fact and predict the decision

Keep the prices, the other checks and the rule fixed. What happens if the order lookup never finishes? What if it finishes and finds zero missing IDs?

```sh
release=examples/wap/release.json
"$sk" call audit_release < "$release" | jq '{verdict, violations}'

jq 'del(.checks.orphan_payment_keys)' "$release" |
  "$sk" call audit_release | jq '{verdict, holds}'

jq '.checks.orphan_payment_keys = 0' "$release" |
  "$sk" call audit_release | jq '{verdict, warnings: .receipts.orders.warnings}'
```

| Supplied result | Decision | What to do next |
|---|---|---|
| Three missing IDs | **Reject** | Find the missing orders or correct the payment references. Audit the corrected draft. |
| No result | **Hold** | Complete the lookup against the exact draft under review. |
| Zero missing IDs | **Pass with a warning** | Investigate the price change separately. The publisher still has final checks to make. |

The last command changes a number in a copy of the request. **It leaves every payment untouched.** This is why a production publisher needs trustworthy measurements and control of the required rules. A pass covers the evidence it was given.

To see a real count change, run the local exercise. It creates the rows in SQLite, executes Sketchy’s generated query, and rebuilds the payments with corrected IDs.

```sh
bash examples/wap/rehearse.sh
```

Draft 41 fails after the count arrives. Draft 42 passes. The final line switches from policy 11 to policy 12 and returns `hold`. The previous check used rules the publisher has since changed. [Follow all six decisions](release.md#rehearse-a-correction).

## Does anyone get paged?

A draft can be wrong while customers still see a good report. Your team may have time to fix it. In this [separate hourly example](../examples/alerts.json), the last healthy publication was at noon. The team allows four hours before a page.

```sh
"$sk" call alert_preview < examples/alerts.json |
  jq -r '.events[] | [.tick, .route] | @tsv'
```

| Time | What the job reports | Proposed action |
|---|---|---|
| 1 pm | A required count is pending. | Wait. |
| 2 pm | Three missing order IDs are confirmed. | Notify the owner. |
| 3 pm | The same problem remains. | No repeat notice. |
| 4 pm | The correction passed, but nobody confirmed publication. | Page once. The old report has reached the four-hour deadline. |
| 5 pm | No job heartbeat. | Keep the incident open. |
| 6 pm | The corrected report is visible and healthy. | Resolve. |

A **tick** is one scheduled check. The scheduler supplies each observation, including a missed run. Sketchy proposes actions. Your notification system decides whether to deliver them. A publisher saying “the draft passed” and a reader saying “I can see the new report” are different facts.

## What should I try first at work?

Pick one table and one past failure you can recognize. Replay an ordinary batch and the faulty batch. Include a legitimate unusual day such as a sale. Check which one would have stopped publication, which one would have interrupted a person, and whether either decision came too late.

- **Have two files?** [Compare one numeric column](../examples/README.md#compare-your-own-files) to find out where they differ.
- **Have regular batches?** [Learn from a CSV](learning.md#from-a-csv-to-the-next-decision) and log the next decision without acting on it.
- **Have a dbt job?** [Run the PostgreSQL rehearsal](../integrations/pilot/README.md) to see which version readers actually get.
- **Want an agent to explain a failed release?** [Give it one read-only tool](api.md#give-an-agent-one-job) and ask which requirement failed.

Before you enable blocking or paging, [review some quiet batches and missed checks](diagnostics.md#how-many-problems-could-be-hiding-in-quiet-periods). If you review only alarms, you never learn what slipped through.
