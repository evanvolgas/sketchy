# What does a false publication hold cost?

A blocked release can leave readers on old data and cost someone time even if it never pages anyone. A bad release can be fresh, wrong and invisible to a distribution monitor. Measure those outcomes separately.

**Recommendation.** Use mandatory checks against independently versioned business records, hold on missing evidence, and keep ordinary shape changes as warnings by default. Require a measured reason to make a particular tail movement blocking. In this simulation, a tail rule prevented 40 additional bad releases for a retailer running discounts. The same rule blocked 480 additional legitimate releases for a retailer introducing premium products. Both runs had exactly the same injected faults.

## How to reproduce

```sh
cargo test --locked --example holds
cargo run --locked --release --example holds
```

The [Rust experiment](../examples/holds.rs) constructs the inputs independently, runs every gated policy through the real [Audit::run](../src/wap.rs) on identical drafts and records the verdicts. The results below are synthetic, including all event frequencies. There is no live publication, paging or wall-clock measurement here. See the separate [PostgreSQL test](publication.md) for a publisher consuming actual Rust decisions.

## What reached readers

Ten thousand independent trials each have one proposed append of 1,000 invoice lines. There are 9,000 ordinary batches, 500 authorized changes, 200 small unit failures, 200 broad unit failures and 100 price swaps. The first scenario makes the authorized change a 20% discount.

| Policy | Benign holds | Benign rejects | Bad releases blocked | Bad releases passed, small / broad / swap | Passes with warnings |
|---|---:|---:|---:|---|---:|
| Publish immediately | 0 | 0 | 0 | 200 / 200 / 100 | 0 |
| Hold on shape alone | 498 | 0 | 200 | 200 / 0 / 100 | 0 |
| Independent ledger + shape warning | 0 | 0 | 500 | 0 / 0 / 0 | 498 |
| Imperfect ledger + shape warning | 0 | 20 | 400 | 40 / 40 / 20 | 518 |
| Imperfect ledger + shape hold | 478 | 20 | 440 | 40 / 0 / 20 | 0 |
| Imperfect ledger + tail hold + shape warning | 0 | 20 | 440 | 40 / 0 / 20 | 478 |

Every gated policy also returned **200 temporary holds for missing evidence**, including 190 healthy and 10 faulty releases. They are counted separately. Those same candidates were evaluated again after restoring full coverage. The table uses the resulting decisions. No legitimate ordinary batch was blocked after that retry. The rows are paired comparisons and should never be added together.

The two imperfect-ledger policies with statistical holds stopped the same bad batches. The general shape rule blocked 478 additional healthy batches. A warning-only response to the shape change exposes evidence for diagnosis while leaving policy owners in control of interruptions.

## Attention and freshness

The following minutes are a scenario model applied to the measured counts. A missing summary triggers a five-minute automated retry. A healthy draft blocked after retry costs 10 owner minutes and delays publication 15 minutes. A blocked fault takes 20 owner minutes and 35 minutes to replace. A bad pass consumes 50 owner minutes and remains visible 45 minutes before downstream discovery and repair. Every blocked or escaped fault and every benign block creates one separate owner interruption. Warnings are retained for offline analysis with no automatic notification or owner time charged. If individually reviewed, add the warning count times the average review cost.

| Policy in discount scenario | Owner interruptions | Owner minutes | Stale minutes | Wrong data visible, minutes |
|---|---:|---:|---:|---:|
| Publish immediately | 500 | 25,000 | 0 | 22,500 |
| Hold on shape alone | 998 | 23,980 | 15,470 | 13,500 |
| Independent ledger + shape warning | 500 | 10,000 | 18,500 | 0 |
| Imperfect ledger + shape warning | 520 | 13,200 | 15,300 | 4,500 |
| Imperfect ledger + shape hold | 998 | 16,780 | 23,870 | 2,700 |
| Imperfect ledger + tail hold + shape warning | 520 | 12,000 | 16,700 | 2,700 |

Staleness here is cumulative delay beyond the planned publication time while readers see an older revision. It excludes exposure to wrong data, which has its own column. A retry delay and a later repair delay on the same draft add together. Totals are summed across isolated trials. Overlapping incidents, on-call queues, lead times and investigation batching would change observed elapsed time. Downstream discovery of every bad pass is an optimistic assumption.

For the imperfect ledger, a discounted catalog gives the tail rule an apparent benefit of 1,200 owner minutes and 1,800 minutes less exposure to bad data, at 1,400 extra stale minutes. Substituting an approved premium assortment for discounts changes the tradeoff. Both statistical holds now block all 500 authorized changes, including 20 already rejected by the stale ledger. Each requires 16,800 owner minutes, 23,900 stale minutes and 2,700 wrong-data minutes. The imperfect ledger with warnings alone still uses 13,200 owner minutes, 15,300 stale minutes and 4,500 wrong-data minutes.

## How much more expensive must a miss be?

Compare the imperfect ledger with and without the tail hold. In the premium scenario, blocking 40 more real defects costs 480 more false blocks. If the incremental damage of a bad pass relative to catching that defect before release is more than **12 times** the cost of one benign block, the tail rule wins on those two terms. These costs should already include the relevant owner and freshness effects. At ten times the false-block cost, it loses. For a catalog in which half of the authorized changes are premium introductions and half discounts, the break-even ratio under these assumptions falls to six.

The ratio depends strongly on prevalence. If only 0.1% of releases were faulty, 40% of faults were broad and the ledger shared 20% of those faults, only 0.008% of releases could benefit from this tail guard. If 5% of all releases were authorized premium changes, 96% of which would pass the imperfect ledger, the guard would block an extra 4.8% of releases in error. The break-even ratio would rise to 600. This is an extrapolation from illustrative rates. Estimate the rates using representative publication history and incident records before enabling a blocking rule.

## Test construction and limits

- A deterministic xorshift generator draws prices from 100, 200, 300, 400, 600, 700, 1,000 and 1,200 cents using 10,000 distinct nonzero starting states. Each trial fits a fresh reference from eight clean 1,000-row batches. The simulation keeps integer cents, uses cuts at 500 and 10,000 cents and requires 200 valid prices.
- Every gate checks total rows, duplicate keys and zero nulls and invalids. These checks are clean in this experiment. Shape measures the largest gap at either numeric cut. All gates evaluate an eight-percentage-point shape review. Strict policies hold the first such breach. The tail policy also holds on the first increase of eight percentage points in the share of prices at or above $100, even though ordinary incident opening would wait for two ticks. This is the current [WAP behavior](wap.md).
- A small or broad unit failure multiplies the first 20 or 200 prices by 100. A swap exchanges the first line's price with a different price. All rows retain their keys. The ledger comparator counts mismatches at the same line ID. The independent ledger is the generator's approved truth, so perfect detection here is an upper bound by construction. The imperfect ledger sees the same broken inputs in one fifth of each fault class and uses stale prices for 4% of authorized changes. All nonzero ledger mismatches reject the candidate.
- The second scenario keeps the same seeds, histories and faults. Its 500 approved changes multiply prices on the first 200 lines by 100, deliberately matching the observed pattern of the broad fault. The [paired unit test](../examples/holds.rs) checks that the approved and broken versions can produce identical histograms and identical imperfect-ledger counts. No tuning of those measurements can distinguish this pair. The missing evidence is an independent versioned record of what change was authorized.
- Partial summaries are marked incomplete, with controls absent, on replicates 12 and 83 of each group of 100 trials, then retried on the exact complete input. There are no other outages or replay races. The identifiers in this simulation are fixture labels. No authenticity or publication guarantees follow from them.

In shadow operation retain the draft identity, policy, owner outcome and delay until a correct version becomes visible. Sample passes as well as holds, reconcile against later customer reports and measure the age of the last good revision. Use independent unit and price provenance or a signed, narrowly scoped change manifest when valid premium launches and real unit errors look alike.
