# Detecting a broken relationship between columns

An incorrect join can assign the wrong currency to each country while preserving both the currency counts and the country counts. The [Rust joint diagnostic](../src/joint.rs) compares **observed pairs**. It also measures how much discrepancy remains if each column's frequencies are allowed to change while the association between them stays stable.

[NannyML's worked example](https://nannyml.readthedocs.io/en/stable/how_it_works/multivariate_drift.html) illustrates how reversing a correlation can leave both marginal distributions untouched. [Evidently's engineering guide](https://www.evidentlyai.com/blog/ml-monitoring-data-drift-how-to-handle) recommends investigating changes in pairwise relationships with a domain expert. Cross-tabulation makes the affected pairs inspectable without assigning artificial numerical order to category labels.

## Try it

Pass this object to MCP tool `joint`, HTTP `POST /v1/joint` or the local CLI.

```sh
cargo run --locked --quiet --bin sketchy -- call joint <<'JSON'
{
  "rows": ["GB", "US"],
  "columns": ["GBP", "USD"],
  "reference": [[90, 10], [10, 90]],
  "current": [[10, 90], [90, 10]]
}
JSON
```

In this synthetic example both columns retain their 50/50 split. The share of all rows in the GB/GBP cell falls from 45% to 5%. Both `row_tv` and `column_tv` are zero. The joint total variation distance is 0.8, and the association residual is 0.8. The fit expects 50 observations in each cell in each period. It uses both windows, so these expectations differ from a forecast based only on the reference.

The result justifies looking at the join key, transaction country definition, currency policy and independent settlement totals. It cannot prove that a join is broken. A change in product mix or a real change in currency choice could produce the same counts.

### Preparing the matrices

1. Choose pairs for which an owner can explain why the relationship matters. Compute both fields from the same underlying rows at one grain. A table containing two independent field profiles has discarded the pairing.
2. Freeze one dictionary per axis for both periods, including explicit null and other buckets as appropriate. Use coarse, approved labels. Small cells and names can expose sensitive information. Preserve the order exactly. The tool validates dimensions and label uniqueness but cannot detect a silently reordered matrix.
3. Aggregate at source. For pre-binned columns an example is `SELECT window_id, country_bin, currency_bin, COUNT(*) FROM invoice_lines GROUP BY window_id, country_bin, currency_bin`. Filter to two approved completed windows in the source job. Reconcile each total against an independent count and check for duplicates and missing partitions. Only then fill genuinely absent pairs with zero. Sketchy's single-column and batch SQL plans do not produce these cross-tabs.
4. Require 2–32 unique labels per axis, each nonblank and at most 128 UTF-8 bytes. Supply nonnegative integer counts, positive totals in both periods and at most 2^53 observations combined. Total variation compares proportions, so also inspect `reference_n` and `current_n` for volume changes.

## What the fit means

Let A and B index the rows and columns and T the period. Sketchy fits the homogeneous association log-linear model with all pairwise interactions and no three-way interaction. In symbols, the fitted counts satisfy

```text
log m[i,j,t] = a[i,j] + b[i,t] + c[j,t]
```

Thus a two-by-two cross-product ratio of fitted counts is constant across periods. Row scaling and column scaling cancel in the ratio. This permits a strong existing dependence and changes in both marginal distributions. A simple independence comparison would flag even a strong *unchanged* dependence. See [Stanford's notes on homogeneous association](https://web.stanford.edu/class/stats305b/notes/Loglinear.html#homogeneous-association).

The implementation starts with all cells equal to one. Each sweep rescales the row totals within each period, then the column totals within each period, then each pair's total pooled across periods. This is iterative proportional fitting. The scaling preserves the model form. The final three sets of margins match the observed sufficient statistics up to numerical tolerance. See [Fienberg's paper on iterative proportional fitting](https://www.stat.cmu.edu/~brian/720-2007-source/nice%20materials/fienberg-on-ipf.pdf) and [the three-way example in §2.4.2](https://stats.lse.ac.uk/bergsma/pdf/cmm1.pdf#page=28). Sources checked December 17, 2026.

For observed shares P and Q and fitted shares U and V in the reference and current windows, respectively, the reported quantities are

```text
joint_tv          = 0.5 × sum |Q - P|
residual_tv_sum   = 0.5 × sum |P - U| + 0.5 × sum |Q - V|
delta_pp          = 100 × (Q - P)                       for each cell
fit.residual_pp   = 100 × [(Q - P) - (V - U)]           for each cell
```

Pooled cell counts are fixed, so the count residuals for the same cell are opposite across periods. Their share residuals therefore have opposite signs too. Consequently the sum of absolute residual changes in percentage points over **all** cells divided by 200 equals the residual TV sum, up to rounding. If the two observed margins are identical across periods, the fitted proportions coincide and the residual TV sum equals joint TV. In general these are different diagnostics. Subtracting them does not identify a causal fraction of the change.

`raw_changes` ranks up to five cells by absolute observed change. `association.residual_changes` ranks up to five by absolute residual change. Both keep signed percentage-point changes and observed counts. The latter also reports the fitted counts. Exact ties retain row-major order. The lists omit changes no larger than 1e−8 percentage points to suppress numerical residue.

The [tests](../tests/joint.rs) include a counterexample. Starting with `[[40,10,20],[10,50,10]]`, multiply rows by 2 and 3 and columns by 3, 1 and 2. Both marginals change. The relationship fits without a three-way interaction and the residual is zero to within 1e−8. Another test scrambles a previously deterministic mapping, giving zero marginal movement and a residual of 0.5.

## Why this evidence stays out of automatic paging

A missing level, an impossible pairing and an uncommon but possible pairing require different handling. Sketchy returns the raw comparisons in each case. Only `fitted` carries an association estimate. The other statuses return `association: null`. No pseudocounts are injected.

| Status | Interpretation and next step |
|---|---|
| `unsupported_margin` | A row or column total is zero in a period. Inspect the lost or new level and coverage. |
| `unsupported_pair` | A pair has zero observations in both windows. Consider an explicit allowed-pairs contract or an approved coarser grid. |
| `sparse_fit` | A fitted cell is below five counts, allowing 1e−10 numerical tolerance. Pool more comparable observations or coarsen. |
| `non_convergent` | The computation became numerically unstable or failed to match margins to a relative tolerance of 1e−10 within 256 sweeps. Investigate boundary cases. |
| `fitted` | The descriptive fit succeeded. Calibration, source checks and a business consequence are still needed. |

The five-count rule and numerical limits are engineering choices. They confer no significance guarantee. To quantify the risk, consider independent random pairings with two equally frequent values on each axis. Fix all row and column totals at k per period. The top-left cell X has weight proportional to `choose(k, X)^2` because X of k items in the first row and k−X of k in the second row must land in the first column. For two independent pairings X and Y the residual TV sum is `abs(X−Y)/k`. The [null calculation](../tests/joint.rs) enumerates the possible pairs with these weights and includes the fitted support guard.

| Rows per window | Probability of a fitted residual ≥ 0.10 with no drift |
|---:|---:|
| 100 | 20.4128% |
| 1,000 | 0.0009434% |

These conditional probabilities describe only the balanced random-pairing experiment. Real records can share invoices, have temporal structure and use uneven dictionaries. Replay the exact grid, support and cadence against labeled history and benign shifts. Budget interventions across every monitored pair and investigate within-cell and higher-order errors separately. A known prohibited combination merits a direct contract even when rare.

Run `cargo test --locked --test joint` to verify the examples and guardrails.
