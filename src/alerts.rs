//! Stateless preview for one owner and publication schedule. No I/O.
use crate::observation::Binding;
use anyhow::{Result, bail, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Verdict {
    Pass,
    Hold,
    Reject,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Observation {
    pub(crate) tick: u64,
    /// Result of auditing the draft, absent when no decision is available.
    pub(crate) verdict: Option<Verdict>,
    /// Independent receipt for a new audited release, not a forecast.
    pub(crate) published: bool,
    /// Aggregate active state from supported monitor observations. Null means unknown.
    pub(crate) incident: Option<bool>,
    /// Independent evidence about impact on readers. Null means unknown.
    pub(crate) impact_confirmed: Option<bool>,
    /// Optional identity from an independent incident source. Increase only
    /// for a distinct, newly confirmed reader incident during an open episode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub(crate) impact_generation: Option<u64>,
    pub(crate) reason: String,
    /// Optional reference to an immutable gate receipt, never raw audit data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) audit_id: Option<String>,
    /// Keep the binding from release_observation intact on scoped schedules.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) release: Option<Binding>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Preview {
    pub(crate) dataset: String,
    /// Require release_observation results for this publication scope.
    /// Without a scope, all publication and health claims are caller-managed.
    pub(crate) scope: Option<String>,
    pub(crate) owner: String,
    pub(crate) last_good_tick: u64,
    pub(crate) warn_after_ticks: u64,
    pub(crate) page_after_ticks: u64,
    /// Healthy published ticks required in a row to clear an open episode. Defaults to one.
    #[serde(default = "one")]
    #[schemars(range(min = 1))]
    pub(crate) recovery_ticks: u16,
    /// Supply one observation per scheduled tick, including missing jobs.
    pub(crate) observations: Vec<Observation>,
}

#[derive(Serialize)]
pub struct Event {
    tick: u64,
    pub(crate) episode_start: u64,
    pub(crate) route: &'static str,
    message: String,
    age_ticks: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) impact_generation: Option<u64>,
}

#[derive(Serialize)]
pub struct Report {
    dry_run: bool,
    owner: String,
    dataset: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    scope: Option<String>,
    observation_mode: &'static str,
    last_good_tick: u64,
    events: Vec<Event>,
    active_since: Option<u64>,
    paged: bool,
    #[serde(skip_serializing_if = "zero")]
    recovery_progress: u16,
}

pub(crate) fn one() -> u16 {
    1
}
fn zero(n: &u16) -> bool {
    *n == 0
}

#[derive(Serialize, Deserialize)]
pub(crate) struct State {
    pub(crate) tick: u64,
    pub(crate) last_good_tick: u64,
    pub(crate) active_since: Option<u64>,
    pub(crate) paged: bool,
    #[serde(default, skip_serializing_if = "zero")]
    pub(crate) recovery_progress: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_impact_generation: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_visible_generation: Option<u64>,
}
pub(crate) fn observation_mode(scoped: bool) -> &'static str {
    if scoped { "scoped" } else { "caller_managed" }
}

impl Preview {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            !self.owner.trim().is_empty() && !self.dataset.trim().is_empty(),
            "owner and dataset required"
        );
        ensure!(
            self.warn_after_ticks > 0 && self.warn_after_ticks < self.page_after_ticks,
            "require 0 < warn_after_ticks < page_after_ticks"
        );
        ensure!(!self.observations.is_empty(), "empty timeline");
        ensure!(self.recovery_ticks > 0, "recovery_ticks must be positive");

        ensure!(
            self.owner.len() <= 256 && self.dataset.len() <= 256,
            "owner or dataset too long"
        );
        ensure!(
            self.scope
                .as_deref()
                .is_none_or(|s| !s.trim().is_empty() && s.len() <= 256),
            "need a nonblank publication scope of at most 256 bytes"
        );
        Ok(())
    }
    pub(crate) fn initial(&self) -> State {
        State {
            tick: self.last_good_tick,
            last_good_tick: self.last_good_tick,
            active_since: None,
            paged: false,
            recovery_progress: 0,
            last_impact_generation: None,
            last_visible_generation: None,
        }
    }
    pub(crate) fn advance(&self, state: &mut State, obs: &Observation) -> Result<Option<Event>> {
        ensure!(
            obs.reason.len() <= 2048
                && obs
                    .audit_id
                    .as_ref()
                    .is_none_or(|id| id.len() == 64 && id.bytes().all(|c| c.is_ascii_hexdigit())),
            "reason exceeds 2048 bytes or invalid audit ID"
        );
        ensure!(state.last_good_tick <= state.tick, "invalid journal cursor");
        let tick = obs.tick;
        ensure!(
            state.tick.checked_add(1) == Some(tick),
            "include every scheduled tick in sequence"
        );
        state.tick = tick;
        ensure!(!obs.reason.trim().is_empty(), "missing observation reason");
        ensure!(
            !obs.published || obs.verdict == Some(Verdict::Pass),
            "published requires an audited pass"
        );
        match (&self.scope, &obs.release) {
            (Some(scope), Some(release)) => {
                release.check(&self.dataset, scope, obs)?;
                if let Some(generation) = release.generation {
                    ensure!(
                        state
                            .last_visible_generation
                            .is_none_or(|last| generation > last),
                        "published generation must advance on each verified close"
                    );
                    state.last_visible_generation = Some(generation);
                }
            }
            // Missing jobs must still age an open episode, never resolve it.
            (Some(_), None) => ensure!(
                !obs.published && obs.verdict.is_none() && obs.audit_id.is_none(),
                "scoped schedules require release_observation for audited closes"
            ),
            (None, Some(_)) => bail!("supply the schedule scope when using release_observation"),
            (None, None) => {}
        }
        if let Some(generation) = obs.impact_generation {
            ensure!(
                obs.impact_confirmed == Some(true) && generation > 0,
                "a positive impact generation requires confirmed reader impact"
            );
            ensure!(
                state
                    .last_impact_generation
                    .is_none_or(|last| last <= generation),
                "impact generation went backwards within an episode"
            );
        }
        let healthy =
            obs.published && obs.incident == Some(false) && obs.impact_confirmed == Some(false);
        let age = tick - state.last_good_tick;
        // One questionable recovery must not silently erase a deadline.
        // While verification is in progress, a healthy tick cannot cause a
        // new escalation. On relapse the original age still applies.
        if healthy && state.active_since.is_some() {
            ensure!(
                state.recovery_progress < self.recovery_ticks,
                "invalid recovery cursor"
            );
            state.recovery_progress += 1;
            if state.recovery_progress < self.recovery_ticks {
                return Ok(None);
            }
        }
        state.recovery_progress = 0;
        let (route, episode_start, action) = if healthy {
            state.last_good_tick = tick;
            state.paged = false;
            state.last_impact_generation = None;
            let Some(start) = state.active_since.take() else {
                return Ok(None);
            };
            ("resolve", start, "Healthy publication confirmed")
        } else if obs.impact_confirmed == Some(true) || age >= self.page_after_ticks {
            // A single publication delay can overlap independently confirmed
            // reader incidents. Never infer their identity from a draft ID.
            let fresh = obs.impact_generation.is_some()
                && obs.impact_generation != state.last_impact_generation;
            if state.paged && !fresh {
                return Ok(None);
            }
            if fresh {
                state.last_impact_generation = obs.impact_generation;
            }
            let repeat = state.paged;
            state.paged = true;
            let why = if repeat {
                "Separate reader impact confirmed"
            } else if obs.impact_confirmed == Some(true) {
                "Reader impact confirmed"
            } else {
                "Deadline for a verified release reached"
            };
            ("page", *state.active_since.get_or_insert(tick), why)
        } else if state.active_since.is_none()
            && (obs.verdict == Some(Verdict::Reject)
                || obs.incident == Some(true)
                || age >= self.warn_after_ticks)
        {
            state.active_since = Some(tick);
            ("owner", tick, "Investigate before the publication deadline")
        } else {
            return Ok(None);
        };
        let message = format!(
            "{} — {action}. {}.",
            self.dataset,
            obs.reason.trim().trim_end_matches('.')
        );

        Ok(Some(Event {
            tick,
            episode_start,
            route,
            message,
            age_ticks: if healthy { 0 } else { age },
            impact_generation: obs.impact_generation,
        }))
    }
    pub fn run(self) -> Result<Report> {
        self.validate()?;
        let mut state = self.initial();
        let mut events = Vec::new();
        for obs in &self.observations {
            if let Some(event) = self.advance(&mut state, obs)? {
                events.push(event);
            }
        }
        Ok(Report {
            dry_run: true,
            owner: self.owner,
            dataset: self.dataset,
            observation_mode: observation_mode(self.scope.is_some()),
            scope: self.scope,
            last_good_tick: state.last_good_tick,
            events,
            active_since: state.active_since,
            paged: state.paged,
            recovery_progress: state.recovery_progress,
        })
    }
}
