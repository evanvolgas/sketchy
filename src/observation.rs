//! Translate one final, single-output release decision and separately collected
//! publication facts into a routing observation. No access to the publisher.
use crate::{
    alerts::{Observation, Verdict},
    wap::{Identity, digest},
};
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Decision {
    #[serde(rename = "reconciliation")]
    _reconciliation: Option<Value>,
    identity: Identity,
    audit_id: String,
    verdict: Verdict,
    violations: Vec<String>,
    holds: Vec<String>,
    // Accept whole receipts, but never copy raw evidence into the timeline.
    #[serde(rename = "warnings")]
    _warnings: Option<Vec<String>>,
    #[serde(rename = "collection")]
    _collection: Option<Value>,
    #[serde(rename = "fields")]
    _fields: Option<Value>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Publication {
    identity: Identity,
    audit_id: String,
    /// Current, independently observed head generation. This adapter assumes +1 commits.
    generation: u64,
}

// Recover only from affirmative, supported decisions. A monitor can return
// incident=false while learning, missing input or waiting for another breach.
// Consume replay / shadow decisions directly, ignoring unrelated diagnostics.
#[derive(Deserialize, JsonSchema)]
struct MonitorDecision {
    tick: u64,
    status: String,
    incident: bool,
    gap: bool,
    learning: bool,
    evidence: Option<Support>,
    signals: Vec<Reading>,
}

#[derive(Deserialize, JsonSchema)]
struct Support {
    reference_windows: u64,
}

#[derive(Deserialize, JsonSchema)]
struct Reading {
    value: Option<f64>,
    threshold: f64,
    breached: bool,
    urgent: bool,
    active: bool,
}

impl MonitorDecision {
    fn incident(&self, tick: u64) -> Result<Option<bool>> {
        ensure!(
            self.tick == tick,
            "monitor decision must match the scheduled tick"
        );
        if self.incident || self.signals.iter().any(|r| r.active) {
            return Ok(Some(true));
        }
        let healthy = self.status == "within_limits"
            && !self.gap
            && !self.learning
            && self
                .evidence
                .as_ref()
                .is_some_and(|e| e.reference_windows > 0)
            && !self.signals.is_empty()
            && self.signals.iter().all(|r| {
                !r.breached
                    && !r.urgent
                    && r.threshold > 0.
                    && r.value.is_some_and(|v| v < r.threshold)
            });
        Ok(healthy.then_some(false))
    }
}

/// A cross-check for accidental changes in transit. The trusted job still
/// authenticates the receipt, current head and independent health checks.
#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Binding {
    dataset: String,
    scope: String,
    tick: u64,
    policy_digest: String,
    pub(crate) generation: Option<u64>,
    checksum: String,
}

impl Binding {
    fn checksum(&self, row: &Observation) -> Result<String> {
        digest((
            "sketchy-observation-v1",
            &self.dataset,
            &self.scope,
            self.tick,
            &self.policy_digest,
            self.generation,
            &row.audit_id,
            &row.verdict,
            row.published,
            row.incident,
            row.impact_confirmed,
            row.impact_generation,
            &row.reason,
        ))
    }

    pub(crate) fn check(&self, dataset: &str, scope: &str, row: &Observation) -> Result<()> {
        ensure!(
            self.dataset == dataset && self.scope == scope && self.tick == row.tick,
            "release observation does not match scheduled dataset, scope and tick"
        );
        ensure!(
            row.audit_id.is_some()
                && row.verdict.is_some()
                && valid_id(&self.policy_digest)
                && row.published == self.generation.is_some()
                && self.generation != Some(0)
                && self.checksum == self.checksum(row)?,
            "changed release observation"
        );
        Ok(())
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ReleaseObservation {
    /// Expected dataset from the schedule, independent of the receipt.
    dataset: String,
    scope: String,
    /// The scheduled data window, not an attempt number.
    tick: u64,
    /// Optional policy pin from the schedule, independent of the receipt.
    approved_policy_digest: Option<String>,
    /// A single-output gate or pg-audit receipt.
    receipt: Decision,
    /// Supply only if this exact audit is currently visible to readers.
    visible: Option<Publication>,
    /// An aligned decision from replay or shadow, instead of incident.
    monitor: Option<MonitorDecision>,
    /// Caller-managed alternative. Only assert false after supported checks.
    incident: Option<bool>,
    /// Independent reader check. Omit if reader health is unknown.
    impact_confirmed: Option<bool>,
    /// Positive external incident generation only on confirmed reader harm.
    #[schemars(range(min = 1))]
    impact_generation: Option<u64>,
}

fn valid_id(id: &str) -> bool {
    id.len() == 64 && id.bytes().all(|c| c.is_ascii_hexdigit())
}

impl ReleaseObservation {
    pub(crate) fn run(self) -> Result<Observation> {
        ensure!(
            self.monitor.is_none() || self.incident.is_none(),
            "supply at most one of monitor and incident"
        );
        let incident = match self.monitor {
            Some(m) => m.incident(self.tick)?,
            None => self.incident,
        };
        ensure!(
            self.impact_generation
                .is_none_or(|g| g > 0 && self.impact_confirmed == Some(true)),
            "a positive impact generation requires confirmed reader impact"
        );
        let d = self.receipt;
        let r = &d.identity.revision;
        ensure!(
            self.approved_policy_digest
                .as_ref()
                .is_none_or(|p| p == &d.identity.policy_digest),
            "receipt policy does not match the schedule's approval"
        );
        ensure!(
            self.dataset == r.dataset && self.scope == r.scope && self.tick == d.identity.tick,
            "receipt does not match the scheduled dataset, scope and tick"
        );
        ensure!(
            self.tick > 0
                && self.dataset.len() <= 256
                && self.scope.len() <= 256
                && valid_id(&d.audit_id)
                && valid_id(&d.identity.policy_digest)
                && [
                    &r.dataset,
                    &r.scope,
                    &r.base_revision,
                    &r.candidate_revision,
                    &r.candidate_digest
                ]
                .iter()
                .all(|s| !s.trim().is_empty())
                && r.base_revision != r.candidate_revision,
            "invalid release identity"
        );
        let expected = if !d.violations.is_empty() {
            Verdict::Reject
        } else if !d.holds.is_empty() {
            Verdict::Hold
        } else {
            Verdict::Pass
        };
        ensure!(
            d.verdict == expected,
            "decision disagrees with holds or violations"
        );
        let generation = self.visible.as_ref().map(|h| h.generation);
        let published = generation.is_some();
        if let Some(head) = self.visible {
            ensure!(
                d.verdict == Verdict::Pass
                    && head.identity == d.identity
                    && head.audit_id == d.audit_id
                    && r.base_generation.checked_add(1) == Some(head.generation),
                "visible publication does not match this passing receipt and next generation"
            );
        }
        let reason = if let Some(first) = d.violations.first().or_else(|| d.holds.first()) {
            let detail: String = first
                .chars()
                .filter(|c| !c.is_control())
                .take(400)
                .collect();
            ensure!(!detail.trim().is_empty(), "missing decision reason");
            detail
        } else if !published {
            "Draft passed, awaiting independent publication evidence".into()
        } else if self.impact_confirmed == Some(true) {
            "Publication is visible but readers are affected".into()
        } else if incident == Some(true) {
            "Publication is visible but the monitor is still active".into()
        } else if incident.is_none() || self.impact_confirmed.is_none() {
            "Publication is visible, awaiting health checks".into()
        } else {
            "Audited release is visible and health checks passed".into()
        };
        let mut observation = Observation {
            tick: self.tick,
            verdict: Some(d.verdict),
            published,
            incident,
            impact_confirmed: self.impact_confirmed,
            impact_generation: self.impact_generation,
            reason,
            audit_id: Some(d.audit_id),
            release: None,
        };
        let mut release = Binding {
            dataset: self.dataset,
            scope: self.scope,
            tick: self.tick,
            policy_digest: d.identity.policy_digest,
            generation,
            checksum: String::new(),
        };
        release.checksum = release.checksum(&observation)?;
        observation.release = Some(release);
        Ok(observation)
    }
}
