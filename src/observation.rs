//! Translate one final, single-output release decision and separately collected
//! publication facts into a routing observation. No access to the publisher.
use crate::{
    alerts::{Observation, Verdict},
    wap::Identity,
};
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Decision {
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

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ReleaseObservation {
    /// Expected dataset from the schedule, independent of the receipt.
    dataset: String,
    scope: String,
    /// The scheduled data window, not an attempt number.
    tick: u64,
    /// A single-output gate or pg-audit receipt.
    receipt: Decision,
    /// Supply only if this exact audit is currently visible to readers.
    visible: Option<Publication>,
    /// Independent monitor and impact checks. Unknown health prevents recovery.
    incident: Option<bool>,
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
            self.impact_generation
                .is_none_or(|g| g > 0 && self.impact_confirmed == Some(true)),
            "a positive impact generation requires confirmed reader impact"
        );
        let d = self.receipt;
        let r = &d.identity.revision;
        ensure!(
            self.dataset == r.dataset && self.scope == r.scope && self.tick == d.identity.tick,
            "receipt does not match the scheduled dataset, scope and tick"
        );
        ensure!(
            self.tick > 0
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
        let published = self.visible.is_some();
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
        } else if self.incident == Some(true) {
            "Publication is visible but the monitor is still active".into()
        } else if self.incident.is_none() || self.impact_confirmed.is_none() {
            "Publication is visible, awaiting health checks".into()
        } else {
            "Audited release is visible and health checks passed".into()
        };
        Ok(Observation {
            tick: self.tick,
            verdict: Some(d.verdict),
            published,
            incident: self.incident,
            impact_confirmed: self.impact_confirmed,
            impact_generation: self.impact_generation,
            reason,
            audit_id: Some(d.audit_id),
        })
    }
}
