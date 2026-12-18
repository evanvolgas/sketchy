//! Diagnostic for an empirical CDF threshold, with optional verified re-binning.
use crate::{Evidence, Window, compare};
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Pair {
    reference: Window,
    current: Window,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShapeCheck {
    /// Absolute cumulative share difference in (0, 1].
    threshold: f64,
    /// Minimum finite values on each side.
    min_rows: u64,
    original: Pair,
    /// Both original snapshots re-counted on the same finer layout.
    refined: Option<Pair>,
}

#[derive(Serialize)]
pub struct Assessment {
    status: &'static str,
    threshold: f64,
    evidence: Evidence,
    /// A suggested interval to subdivide, with null for an unbounded endpoint.
    #[serde(skip_serializing_if = "Option::is_none")]
    inspect: Option<[Option<f64>; 2]>,
}

#[derive(Serialize)]
pub struct Report {
    original: Assessment,
    #[serde(skip_serializing_if = "Option::is_none")]
    refined: Option<Assessment>,
}

fn reconciles(coarse: &Window, fine: &Window) -> Result<()> {
    ensure!(
        coarse.tick == fine.tick
            && coarse.series == fine.series
            && coarse.layout.column == fine.layout.column,
        "refinement changed scope"
    );
    ensure!(
        coarse.counts.invalid == fine.counts.invalid && coarse.counts.nulls == fine.counts.nulls,
        "refinement changed missing or invalid counts"
    );
    ensure!(
        fine.layout.cuts.len() > coarse.layout.cuts.len(),
        "add at least one cut"
    );
    let mut i = 0;
    let mut sum = 0;
    for (j, &n) in fine.counts.bins.iter().enumerate() {
        sum += n;
        if fine.layout.cuts.get(j) == coarse.layout.cuts.get(i) {
            ensure!(
                sum == coarse.counts.bins[i],
                "refinement does not recover original counts"
            );
            i += 1;
            sum = 0;
        }
    }
    ensure!(
        i == coarse.counts.bins.len(),
        "refinement lost an original cut"
    );
    Ok(())
}

impl ShapeCheck {
    fn assess(&self, pair: &Pair) -> Result<Assessment> {
        let (a, b) = (&pair.reference, &pair.current);
        let layout = &a.layout;
        ensure!(
            a.complete
                && b.complete
                && a.series == b.series
                && !a.series.trim().is_empty()
                && *layout == b.layout
                && !layout.cuts.is_empty(),
            "require complete, aligned numeric windows"
        );
        let evidence = compare(layout, &a.counts, 1, &b.counts)?;
        let mut inspect = None;
        let status = if a.counts.valid() < self.min_rows || b.counts.valid() < self.min_rows {
            "insufficient"
        } else if evidence
            .shape
            .is_some_and(|v| v - 4.0 * f64::EPSILON >= self.threshold || v == 1.0)
        {
            // Leave borderline cases unresolved rather than treating the
            // rounded difference of two fractions as proof of a breach.
            "at_or_above"
        } else if evidence
            .shape_upper_bound
            .is_some_and(|v| v < self.threshold)
        {
            "below"
        } else {
            if let Some(i) = evidence.refine_bin {
                inspect = Some([
                    i.checked_sub(1).map(|k| layout.cuts[k]),
                    layout.cuts.get(i).copied(),
                ]);
            }
            "unresolved"
        };
        Ok(Assessment {
            status,
            threshold: self.threshold,
            evidence,
            inspect,
        })
    }

    pub fn run(self) -> Result<Report> {
        ensure!(
            self.min_rows > 0 && self.threshold > 0. && self.threshold <= 1.,
            "invalid support or threshold"
        );
        let original = self.assess(&self.original)?;
        let refined = if let Some(fine) = &self.refined {
            let assessment = self.assess(fine)?;
            reconciles(&self.original.reference, &fine.reference)?;
            reconciles(&self.original.current, &fine.current)?;
            Some(assessment)
        } else {
            None
        };
        Ok(Report { original, refined })
    }
}
