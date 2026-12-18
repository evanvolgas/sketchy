//! Evaluate human interruptions on one fully adjudicated publication schedule.
//! This uses the live routing state machine, never a second set of alert rules.
use crate::alerts::{Observation, Preview, observation_mode};
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Thresholds {
    warn_after_ticks: u64,
    page_after_ticks: u64,
    #[serde(default = "crate::alerts::one")]
    #[schemars(range(min = 1))]
    recovery_ticks: u16,
}

impl Thresholds {
    fn apply(&self, preview: &mut Preview) {
        preview.warn_after_ticks = self.warn_after_ticks;
        preview.page_after_ticks = self.page_after_ticks;
        preview.recovery_ticks = self.recovery_ticks;
    }
}

#[derive(Clone, Copy, PartialEq, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum Need {
    Clean,
    Owner,
    Page,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Label {
    first: u64,
    last: u64,
    /// Clean means no interruption was warranted. One owner or page interval
    /// represents one incident that required that specific route.
    needed: Need,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Costs {
    miss_owner: u64,
    miss_page: u64,
    owner_notice: u64,
    page: u64,
    late_tick: u64,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Budgets {
    max_misses: u64,
    max_missed_pages: u64,
    max_owner_notices: u64,
    max_pages: u64,
    /// Worst delay of an individual match. Set a separate limit for misses.
    max_delay_ticks: u64,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Holdout {
    /// First scheduled tick reserved for testing the training winner.
    first_tick: u64,
    /// Absolute budgets for this later period alone.
    budgets: Budgets,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Backtest {
    dataset: String,
    /// Match the same scope used for alert_preview and journal recording.
    scope: Option<String>,
    owner: String,
    last_good_tick: u64,
    /// Exactly one observation per tick as in alert_preview.
    observations: Vec<Observation>,
    candidates: Vec<Thresholds>,
    /// Sorted, disjoint, inclusive. Unlabeled ticks prevent selection.
    labels: Vec<Label>,
    /// Integer weights per event or tick, each between 1 and 1,000,000,000.
    costs: Costs,
    budgets: Budgets,
    /// Optional forward test. No label may cross the split.
    holdout: Option<Holdout>,
}

#[derive(Default, Serialize)]
struct Coverage {
    clean_ticks: u64,
    owner_incidents: u64,
    page_incidents: u64,
    unlabeled_ticks: u64,
}

impl Coverage {
    fn measure(last_good_tick: u64, end: u64, labels: &[Label]) -> Result<Self> {
        let mut coverage = Self::default();
        let mut previous = last_good_tick;
        let mut reviewed = 0;
        for l in labels {
            ensure!(
                l.first > previous && l.last >= l.first && l.last <= end,
                "labels must be chronological, disjoint and within the timeline"
            );
            let length = l.last - l.first + 1;
            reviewed += length;
            previous = l.last;
            match l.needed {
                Need::Clean => coverage.clean_ticks += length,
                Need::Owner => coverage.owner_incidents += 1,
                Need::Page => coverage.page_incidents += 1,
            }
        }
        coverage.unlabeled_ticks = end - last_good_tick - reviewed;
        Ok(coverage)
    }

    fn blockers(&self) -> Vec<&'static str> {
        let mut out = vec![];
        if self.unlabeled_ticks != 0 {
            out.push("unlabeled_ticks");
        }
        if self.clean_ticks == 0 {
            out.push("no_clean_ticks");
        }
        if self.owner_incidents == 0 {
            out.push("no_owner_incidents");
        }
        if self.page_incidents == 0 {
            out.push("no_page_incidents");
        }
        out
    }
}

#[derive(Default, Serialize)]
struct Score {
    warn_after_ticks: u64,
    page_after_ticks: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    recovery_ticks: Option<u16>,
    owner_notices: u64,
    pages: u64,
    resolutions: u64,
    matched_owner: u64,
    matched_page: u64,
    missed_owner: u64,
    missed_pages: u64,
    missed: u64,
    clean_owner_notices: u64,
    unmatched_pages: u64,
    unlabeled_interruptions: u64,
    delay_ticks: u64,
    worst_delay_ticks: u64,
    cost: Option<u64>,
    over_budget: Vec<&'static str>,
}

impl Score {
    fn replay(
        preview: &Preview,
        labels: &[Label],
        coverage: &Coverage,
        costs: &Costs,
        budgets: &Budgets,
        period: std::ops::Range<usize>,
    ) -> Result<Self> {
        preview.validate()?;
        let mut state = preview.initial();
        let mut score = Score {
            warn_after_ticks: preview.warn_after_ticks,
            page_after_ticks: preview.page_after_ticks,
            recovery_ticks: (preview.recovery_ticks != 1).then_some(preview.recovery_ticks),
            ..Self::default()
        };
        let (mut next, mut matched) = (0, false);
        // Advance through the prefix even on the later test. Dropping an
        // open page, recovery streak or generation at the split changes routes.
        for (index, obs) in preview.observations[..period.end].iter().enumerate() {
            let Some(event) = preview.advance(&mut state, obs)? else {
                continue;
            };
            if index < period.start {
                continue;
            }
            let route = match event.route {
                "resolve" => {
                    score.resolutions += 1;
                    continue;
                }
                "owner" => {
                    score.owner_notices += 1;
                    Need::Owner
                }
                "page" => {
                    score.pages += 1;
                    Need::Page
                }
                _ => anyhow::bail!("unknown interruption route"),
            };
            while next < labels.len() && labels[next].last < obs.tick {
                next += 1;
                matched = false;
            }
            let Some(label) = labels.get(next).filter(|l| l.first <= obs.tick) else {
                score.unlabeled_interruptions += 1;
                continue;
            };
            // A stale deadline cannot earn credit for another incident.
            // An explicit new reader incident gets its own page in an
            // existing episode. The label still has to cover that page.
            if !matched
                && label.needed == route
                && (event.episode_start >= label.first || event.impact_generation.is_some())
            {
                matched = true;
                if route == Need::Page {
                    score.matched_page += 1
                } else {
                    score.matched_owner += 1
                }
                let delay = obs.tick - label.first;
                score.delay_ticks += delay;
                score.worst_delay_ticks = score.worst_delay_ticks.max(delay);
            } else if route == Need::Page {
                score.unmatched_pages += 1;
            } else if label.needed == Need::Clean {
                score.clean_owner_notices += 1;
            }
        }
        score.missed_owner = coverage.owner_incidents - score.matched_owner;
        score.missed_pages = coverage.page_incidents - score.matched_page;
        score.missed = score.missed_owner + score.missed_pages;
        // Interval lengths and all event counts are bounded by the tick limit.
        if coverage.unlabeled_ticks == 0 {
            score.cost = Some(
                score.missed_owner * costs.miss_owner
                    + score.missed_pages * costs.miss_page
                    + score.owner_notices * costs.owner_notice
                    + score.pages * costs.page
                    + score.delay_ticks * costs.late_tick,
            );
        }
        for (value, cap, reason) in [
            (score.missed, budgets.max_misses, "misses"),
            (score.missed_pages, budgets.max_missed_pages, "missed_pages"),
            (
                score.owner_notices,
                budgets.max_owner_notices,
                "owner_notices",
            ),
            (score.pages, budgets.max_pages, "pages"),
            (
                score.worst_delay_ticks,
                budgets.max_delay_ticks,
                "delay_ticks",
            ),
        ] {
            if value > cap {
                score.over_budget.push(reason);
            }
        }
        Ok(score)
    }
}

impl Backtest {
    pub fn run(self) -> Result<Value> {
        let n = self.observations.len();
        ensure!(
            (1..=64).contains(&self.candidates.len())
                && (1..=10000).contains(&n)
                && self.labels.len() <= n
                && (self.holdout.is_some() || self.candidates.len() * n <= 100_000),
            "require 1..64 candidates, 1..10000 ticks, 100000 evaluations at most"
        );
        let costs = &self.costs;
        ensure!(
            [
                costs.page,
                costs.owner_notice,
                costs.miss_owner,
                costs.miss_page,
                costs.late_tick
            ]
            .into_iter()
            .all(|v| (1..=1_000_000_000).contains(&v)),
            "cost weights must each be in 1..1000000000"
        );
        let mut preview = Preview {
            dataset: self.dataset,
            scope: self.scope,
            owner: self.owner,
            observations: self.observations,
            last_good_tick: self.last_good_tick,
            warn_after_ticks: self.candidates[0].warn_after_ticks,
            page_after_ticks: self.candidates[0].page_after_ticks,
            recovery_ticks: self.candidates[0].recovery_ticks,
        };
        for (index, obs) in preview.observations.iter().enumerate() {
            ensure!(
                preview.last_good_tick.checked_add(index as u64 + 1) == Some(obs.tick),
                "include every scheduled tick in sequence"
            );
        }
        let split = if let Some(h) = &self.holdout {
            let ix = preview
                .observations
                .partition_point(|o| o.tick < h.first_tick);
            ensure!(
                ix > 0 && ix < n,
                "holdout must leave at least one earlier and one later tick"
            );
            ix
        } else {
            n
        };
        let end = preview.observations[split - 1].tick;
        let cut = if self.holdout.is_some() {
            ensure!(
                self.candidates.len() * split + n <= 100_000,
                "at most 100000 evaluations including holdout replay"
            );
            self.labels.partition_point(|l| l.first <= end)
        } else {
            self.labels.len()
        };
        let (earlier, later) = self.labels.split_at(cut);
        ensure!(
            earlier.iter().all(|l| l.last <= end),
            "labels must stay within one period"
        );
        let coverage = Coverage::measure(preview.last_good_tick, end, earlier)?;
        let mut blockers = coverage.blockers();
        let mut scores = Vec::new();
        for candidate in &self.candidates {
            candidate.apply(&mut preview);
            scores.push(Score::replay(
                &preview,
                earlier,
                &coverage,
                costs,
                &self.budgets,
                0..split,
            )?);
        }
        let best = scores
            .iter()
            .enumerate()
            .filter(|(_, s)| s.over_budget.is_empty())
            .min_by_key(|(i, s)| {
                (
                    s.cost,
                    s.missed_pages,
                    s.missed,
                    s.pages,
                    s.owner_notices,
                    s.delay_ticks,
                    *i,
                )
            })
            .map(|(i, _)| i);
        if best.is_none() {
            blockers.push("no_candidate_within_budget");
        }
        let winner = best.filter(|_| blockers.is_empty());
        let mut result = json!({"dry_run":true,"observation_mode":observation_mode(preview.scope.is_some()),
            "coverage":coverage,"scores":scores,"selected":winner});
        if let Some(h) = &self.holdout {
            let support = Coverage::measure(end, preview.observations[n - 1].tick, later)?;
            // Validate the entire timeline even when there was no winner.
            let candidate = &self.candidates[winner.unwrap_or(0)];
            candidate.apply(&mut preview);
            let score =
                Score::replay(&preview, later, &support, &self.costs, &h.budgets, split..n)?;
            let mut reasons = support.blockers();
            if winner.is_none() {
                reasons.push("no_training_winner");
            } else if !score.over_budget.is_empty() {
                reasons.push("over_budget");
            }
            if !reasons.is_empty() {
                blockers.push("holdout_failed");
                result["selected"] = Value::Null;
            }
            result["holdout"] = json!({"first_tick":h.first_tick,"training_winner":winner,
                "coverage":support,"blockers":reasons,"score":winner.map(|_|score)});
        }
        result["selection_blockers"] = json!(blockers);
        Ok(result)
    }
}
