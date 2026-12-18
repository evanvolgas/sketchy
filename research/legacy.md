# What the original Sketchy actually detects

In the [December 2024 demo](https://github.com/evanvolgas/sketchy/tree/7a297f6284cc7ad0139423ca84044441154c1221), **898 of 898 retained rows** were labeled anomalous and **all 41 distribution checks** fired in my replay. These results have different causes. Changing the row classifier leaves every distribution flag unchanged. The CSVs have no incident labels, so these counts cannot tell us how often the detector is right.

## One filter creates a volume alarm

The [demo prints country differences and then restricts both inputs to shared countries](https://github.com/evanvolgas/sketchy/blob/7a297f6284cc7ad0139423ca84044441154c1221/main.py#L14-L32). This removes 73 rows across 19 new countries from the second file. A drop of 2.80% (999 to 971) becomes a drop of 10.11% (999 to 898), just over the demo's 10% threshold. The filter also hides new-country sales from the numeric comparisons. Keep global volume independent of which segments qualify for a comparison. Measure segment composition separately.

Even the raw volumes have different denominators. Here are the [probe](#historical-probe) results before filtering, using the checked-in [OnlineRetail.csv](https://github.com/evanvolgas/sketchy/blob/7a297f6284cc7ad0139423ca84044441154c1221/OnlineRetail.csv#L1-L1000) and [different.csv](https://github.com/evanvolgas/sketchy/blob/7a297f6284cc7ad0139423ca84044441154c1221/different.csv#L1-L972).

| Property | Baseline | Comparison |
|---|---:|---:|
| Rows | 999 | 971 |
| First to last timestamp, as recorded | Dec 1, 2010 08:26–12:43 | Dec 1, 2010 12:49 through Dec 9, 2011 10:26 |
| Distinct calendar dates | 1 | 271 |
| Distinct countries | 4 | 23 |
| Distinct invoices | 66 | 885 |
| Invoices with one observed line | 12 | 814 |
| Missing customer ID | 1 | 240 |
| Unit price differs from its two-decimal rounding | 0 | 966 |

The [invoice features](https://github.com/evanvolgas/sketchy/blob/7a297f6284cc7ad0139423ca84044441154c1221/main.py#L34-L57) repeat a within-file total on each line. An invoice with 20 lines gets 20 votes. A partially observed invoice looks smaller. In the replay, median items per invoice computed this way fell from 160 to 4. The baseline contains just **one invoice each** for Australia, France and the Netherlands. We cannot infer a purchasing collapse from this pair. For invoice metrics, require complete invoices and aggregate once per invoice. For line metrics, keep lines and account for clustering by invoice. Treat the price precision and missingness changes as leads for investigation pending a contract or owner judgment.

## Two independent detection paths

**Row scoring.** [AnomalyDetector.predict](https://github.com/evanvolgas/sketchy/blob/7a297f6284cc7ad0139423ca84044441154c1221/sketchy.py#L145-L167) compares raw scores with zero. Both [IsolationForest](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.IsolationForest.html#sklearn.ensemble.IsolationForest.offset_) and [EllipticEnvelope](https://scikit-learn.org/1.6/modules/generated/sklearn.covariance.EllipticEnvelope.html#sklearn.covariance.EllipticEnvelope.offset_) apply a fitted offset before making a zero comparison. In the replay, even the largest raw forest score was negative (−0.346), while the offset was −0.501. Calling the same fitted forest's `predict` flagged 176 of 898. On 1,000 synthetic Gaussian training rows each wrapper independently flagged 1,000 rows and each native model flagged 100, consistent with the configured 0.1 contamination. This verifies a bug. A fitted outlier fraction still says little about whether an entire window needs intervention.

**Distribution scoring.** [The comparison function](https://github.com/evanvolgas/sketchy/blob/7a297f6284cc7ad0139423ca84044441154c1221/sketchy.py#L205-L251) ignores its detector argument. It tests global row count, eight global medians and eight medians for each of four retained countries. It uses absolute percentage change over 10% for every check. A zero baseline and a nonzero replacement receive a synthetic 999.9% magnitude. The [point preprocessing](https://github.com/evanvolgas/sketchy/blob/7a297f6284cc7ad0139423ca84044441154c1221/sketchy.py#L80-L84) turns missing numeric entries into zeros. The distribution path ignores missing entries when computing the median. Neither path tracks missingness directly.

### How much noise comes from the denominator?

I compared 10,000 pairs of independent Gaussian samples, each containing 101 values with standard deviation 1. For each row below I translated the *same* paired draws by the indicated constant. There is no population shift within a pair. The [probe](#historical-probe) vectorizes the percentage rule and checks its first ten results per translation against the upstream function.

| Population mean in both windows | Median flags |
|---:|---:|
| 0 | 9,663 / 10,000 |
| 1 | 5,664 / 10,000 |
| 100 | 0 / 10,000 |

A universal relative threshold becomes unstable near zero. In a separate direct call, changing every zero to 10⁻¹² produced a flag that displayed both medians as 0.00. Starting with 1,000 ones, replacing 100 with 100s or 400 with nulls produced no flags. Doubling all values did fire. Use a business-unit tolerance wherever one exists and include tail and missingness checks. These controlled failures estimate neither a production alert rate nor the expected benefit of a replacement.

## Ideas worth recovering

- The [2018 Spark branch](https://github.com/evanvolgas/sketchy/blob/50405188ec853334c9fb90e159069c565f4387c9/sketchy.py#L20-L38) exposes a useful `profile(df)` primitive. Return compact summaries from the source. Combine supported measures in one aggregation per compatible scan.
- [An earlier comparator](https://github.com/evanvolgas/sketchy/blob/5f2ad5f918a853cc7a16a14ab3f9e016435912a3/sketchy.py#L495-L518) used the union of category labels. Preserve that idea with a bounded vocabulary and explicit residual mass. Its individual p-value cutoff cannot by itself budget incidents across many checks.
- [An earlier desired report](https://github.com/evanvolgas/sketchy/blob/be3553a28c25e017e4738dd98bad933a12a76d1b/wanted_result.yml#L1-L18) distinguished global, group and point findings. Keep the first two as evidence in one incident. Require explicit opt-in to expose records. The [current demo](https://github.com/evanvolgas/sketchy/blob/7a297f6284cc7ad0139423ca84044441154c1221/main.py#L75-L94) prints the first five flagged transactions in input order.
- The [two definitions of process_csv_file](https://github.com/evanvolgas/sketchy/blob/7a297f6284cc7ad0139423ca84044441154c1221/sketchy.py#L170-L274) both retain every chunk before concatenation. The active definition skips predictions when columns are omitted. A streaming replacement should test bounded state and make unsupported fields visible.

## Fair comparison for a successor

1. Keep these CSVs as a fixture for parsing, differing coverage and explanation. Test that new segments remain visible and that coverage warnings prevent an unsupported volume conclusion.
2. Compare the original 10% median rule, a tuned median rule, an exact distribution reference and the bounded implementation on identical windows. For a test of row ranking alone, include the corrected native model. Hold the incident grouping policy fixed when isolating detector effects.
3. Split chronologically into baseline, tuning and unseen evaluation. Use full business cycles, paired deterministic corruption schedules and separate labeled production replays. Include harmless shifts and changes that preserve medians. Keep related records together and replay incomplete, corrected and duplicate windows.
4. Report incident recall, false incidents per monitored unit of time, time to first useful alert, duplicates per incident, monitoring coverage and compute cost. Count abstentions and blind spots. Freeze the policy before the holdout and publish results by sample size and segment support.

## Reproduce

Run from this project's root with Git and uv. The script runs code from the pinned public revision, extracts its four inputs into a temporary directory, redirects the two Desktop paths and captures the demo's printed output. It needs the legacy Python dependencies once, including Torch and UMAP imported at module scope.

```sh
work=$(mktemp -d)
git clone --quiet https://github.com/evanvolgas/sketchy.git "$work/sketchy"
sed -n '/^```python$/,/^```$/p' research/legacy.md | sed '1d;$d' > "$work/legacy_probe.py"
uv run --python 3.12 "$work/legacy_probe.py" "$work/sketchy"
```

I ran the probe on macOS arm64 with the pinned direct dependencies on December 17, 2026. The source tree has no dependency lock. PCA matrix multiplication emitted runtime warnings here. The probe verifies finite transformed values and scores, and checks that native predictions agree with applying the fitted offset. The precise native counts may vary across numerical environments.

## Historical probe

This appendix records the harness used to run the predecessor against its native dependencies. The Rust project has no Python imports or Python build step.

```python
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "numpy==2.2.6", "pandas==2.3.3", "scikit-learn==1.6.1",
#     "scipy==1.17.1", "umap-learn==0.5.7", "numba==0.61.2", "torch==2.7.1",
# ]
# ///
"""Run the Python demo from a pinned revision. See legacy.md for invocation."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

REV = "7a297f6284cc7ad0139423ca84044441154c1221"


def describe(frame):
    dates = pd.to_datetime(frame.InvoiceDate, format="%m/%d/%y %H:%M")
    invoice_rows = frame.InvoiceNo.value_counts()
    return {
        "rows": len(frame),
        "countries": frame.Country.nunique(),
        "start": str(dates.min()),
        "end": str(dates.max()),
        "dates": dates.dt.date.nunique(),
        "invoices": len(invoice_rows),
        "invoices_per_country": frame.groupby("Country").InvoiceNo.nunique().to_dict(),
        "single_line": int((invoice_rows == 1).sum()),
        "missing_customer": int(frame.CustomerID.isna().sum()),
        "price_differs_from_2dp": int((frame.UnitPrice != frame.UnitPrice.round(2)).sum()),
    }


def replay(path, demo):
    # Use the published preprocessing code. Capture results before main prints
    # individual transactions. Only redirect its two hard-coded input paths.
    read = pd.read_csv
    predict = demo.AnomalyDetector.predict
    observed = {}

    def observe(model, x):
        labels, scores, envelope = predict(model, x)
        fitted = model.isolation_forest
        components = model.pca.transform(model._prepare_data(x))
        assert np.isfinite(components).all() and np.isfinite(scores).all()
        native = fitted.predict(components)
        assert np.array_equal(native == -1, scores < fitted.offset_)
        observed.update(
            rows=len(x), flagged=int((labels == -1).sum()),
            fitted_predict=int((native == -1).sum()),
            max_score=float(scores.max()), offset=float(fitted.offset_),
        )
        return labels, scores, envelope

    for name in ("OnlineRetail.csv", "different.csv"):
        print(name, describe(read(path / name)))

    output = StringIO()
    with (
        patch.object(pd, "read_csv", lambda f: read(path / Path(f).name)),
        patch.object(demo.AnomalyDetector, "predict", observe),
        redirect_stdout(output),
    ):
        demo.main()
    print("main.py", observed)
    lines = output.getvalue().splitlines()
    report = lines[lines.index("Global Distribution Anomalies:"):]
    print("Distribution flags", sum(line.startswith("- ") for line in report))
    print("\n".join(report))


def controls(legacy):
    # Test labels on the very data used to fit each model.
    x = np.random.default_rng(945).standard_normal((1000, 2))
    for method in ("isolation_forest", "elliptic_envelope", "both"):
        model = legacy.AnomalyDetector(method=method, n_jobs=1).fit(x)
        labels, _, _ = model.predict(x)
        flags = [m.predict(x) == -1 for m in
                 (model.isolation_forest, model.elliptic_envelope) if m is not None]
        print(method, "training flags", int((labels == -1).sum()),
              "native flags (OR if both)", int(np.logical_or.reduce(flags).sum()))

    def report(a, b):
        result = StringIO()
        with redirect_stdout(result):
            legacy.analyze_and_print_results(
                pd.DataFrame({"x": a}), pd.DataFrame({"x": b}), None, ["x"]
            )
        return [line for line in result.getvalue().splitlines() if line.startswith("- ")]

    one = np.ones(1000)
    print("upper 10% jump", report(one, np.r_[one[:900], one[:100] * 100]))
    print("40% missing", report(one, np.r_[one[:600], np.full(400, np.nan)]))
    print("near-zero", report(one * 0, one * 1e-12))
    print("positive control", report(one, one * 2))

    # Same paired windows for every translation. Vectorize the exact median
    # rule for speed, validating the first 10 against the upstream function.
    rng = np.random.default_rng(2945)
    windows = rng.standard_normal((10000, 2, 101))
    medians = np.median(windows, axis=-1)
    for shift in (0, 1, 100):
        a, b = (medians + shift).T
        assert (a != 0).all()
        flagged = np.abs((b - a) / a * 100) > 10
        for pair, expected in zip(windows[:10], flagged):
            assert bool(report(*(pair + shift))) == expected
        print("unchanged windows", shift, "flags", int(flagged.sum()), "/", len(a))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("repo", type=Path, help="local clone of evanvolgas/sketchy")
    opts = args.parse_args()
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        for name in ("main.py", "sketchy.py", "OnlineRetail.csv", "different.csv"):
            data = subprocess.check_output(
                ["git", "--no-replace-objects", "-C", str(opts.repo), "show", f"{REV}:{name}"]
            )
            (path / name).write_bytes(data)
        sys.path.insert(0, tmp)
        import main as demo
        import sketchy

        replay(path, demo)
        controls(sketchy)


if __name__ == "__main__":
    main()
```
