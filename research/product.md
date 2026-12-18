# Could product context catch smaller price errors?

The [initial retail replay](retail.md) detected just **51 of 97** one-day cases in which prices were multiplied by 100 for a small cohort of invoices. It opened no incidents in the corresponding unmodified history. A price of £50 may be unremarkable across a store and extraordinary for a specific SKU. We measured whether an upstream field expressing each price relative to the product's historical median can expose that difference.

This is **exploratory**. We used the same [UCI Online Retail](https://doi.org/10.24432/C5BW33) dates after inspecting the aggregate result. We also changed the seasonality, training length, rule and persistence. These numbers cannot isolate the causal effect of the feature or prove future performance.

## Method

- Using the [same workbook and date treatment](retail.md), take positive prices from December 2, 2010 through March 31, 2011. Compute the lower median for every StockCode with at least ten observations. Count line items, so the estimates can overrepresent large orders.
- At collection time join each line to the frozen medians. Compute the fraction of matched lines priced at least 20 times their own median. Keep unmatched lines outside this denominator and count them separately. The experiment encodes them in the invalid counter of the derived field. Monitor join coverage separately in a real deployment.
- Starting April 1, pool the first 30 dates with at least 200 matched lines into one reference. Open on one supported increase above or at each indicated limit. Close after two supported observations below 80% of that threshold. Use the same 130-day evaluation period from August 1 through December 8 with 111 supported days. Keep monitor state from earlier dates.
- For each eligible date, replay the unchanged past and one altered day. As before, assign all lines of each invoice to one hash bucket. Multiply prices in buckets 0 and 1 by 100. Count only a fresh opening on that day absent from the original history. Keep exposures with changed prices but no matched products in the denominator. Repeat using five other disjoint pairs of buckets, 2–3 through 10–11. These share the same days and reference. They are sensitivity checks.

## Measured results

| Increase in extreme-price share | Background openings | Active background days | Original cohort hits | Other cohort hits |
|---|---:|---:|---:|---|
| 0.1 percentage point | 8 | 29 | 65/97 | 56/93, 60/91, 55/90, 64/95, 62/89 |
| 0.2 percentage point | 2 | 4 | 80/97 | 76/93, 74/91, 69/90, 84/95, 78/89 |
| 0.5 percentage point | 1 | 2 | 75/97 | 69/93, 65/91, 64/90, 73/95, 75/89 |

The most sensitive threshold produced fewer fresh detections. A monitor already open during a fault cannot create a second opening. Measure missed escalations within ongoing incidents before deciding to merge every later change. Unmodified days have unknown business impact, so background openings measure attention only.

Of 254,856 evaluation lines, 74,899 had no qualifying reference (29.4%). The lookup had 2,158 entries. New products need a separate path. Keep population checks and preferably validate units against the authoritative product catalog. In particular, the lookup can miss price decreases, historical errors, promotions, currency changes and products with many price tiers. We did not test detection of every one of those cases here.

Use the download commands in [retail.md](retail.md), then run the [Rust experiment](../examples/product.rs).

```sh
cargo run --locked --release --example product -- "$work/retail.xlsx"
```

**Subsequent evidence.** The earlier-year [replication](replication.md) failed our criterion. The apparent advantage over the selected raw-price rule did not travel to that period.
