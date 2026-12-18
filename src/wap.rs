//! Write–audit–publish. A deterministic pre-publication decision, never a write.
//! The publisher must authenticate the receipt and compare revisions atomically.
use crate::{Action, Decision, Evidence, Monitor, Policy, Window, compare};
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Revision {
    pub dataset: String,
    /// Exact publication scope, e.g. one business partition.
    pub scope: String,
    pub base_revision: String,
    /// Monotone publication generation prevents reuse after rollback.
    pub base_generation: u64,
    pub candidate_revision: String,
    /// Content or immutable manifest fingerprint supplied by the trusted job.
    pub candidate_digest: String,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Append,
    Replace,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Field {
    pub policy: Policy,
    /// Absolute permitted counts per candidate, independent of drift.
    pub max_nulls: u64,
    pub max_invalid: u64,
    /// When false, keep review rules visible without holding the release.
    pub hold_on_review: bool,
    /// Optional same-tick discrepancy limit against the old partition for replacements.
    pub max_replacement_shape: Option<f64>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    pub mode: Mode,
    /// Every required series must be supplied exactly once.
    pub fields: Vec<Field>,
    /// Keys identify independent checks, values are maximum allowed violation counts.
    pub limits: BTreeMap<String, u64>,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvidenceSet {
    /// Approved prior profiles only. The candidate must never enter training.
    pub history: Vec<Window>,
    /// For replacement, a same-tick profile from the expected published revision.
    pub published: Option<Window>,
    pub candidate: Window,
}
#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Audit {
    /// Optional bound sql_reconcile query and final count vector.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reconciliation: Option<crate::sql::reconcile::Reconcile>,
    pub revision: Revision,
    pub contract: Contract,
    pub tick: u64,
    /// Independent manifest count for the candidate scope.
    pub expected_rows: u64,
    /// Optional exact split of expected_rows into disjoint named partitions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_partitions: Option<BTreeMap<String, u64>>,
    /// Final candidate counts. Omit a key when its count is unknown, even on a closed day.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partition_rows: Option<BTreeMap<String, u64>>,
    /// Observed counts of violations. An absent required result holds publication.
    pub checks: BTreeMap<String, u64>,
    /// Map from contract series names to profiles.
    pub profiles: BTreeMap<String, EvidenceSet>,
}
#[derive(Debug, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Identity {
    /// Pin this independently when requiring a keyed comparison.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reconciliation_plan_id: Option<String>,
    #[serde(flatten)]
    pub revision: Revision,
    pub tick: u64,
    pub expected_rows: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_partitions: Option<BTreeMap<String, u64>>,
    pub policy_digest: String,
}
#[derive(Debug, Serialize)]
pub struct Outcome {
    pub seasonal: Decision,
    pub replacement: Option<Evidence>,
}
#[derive(Debug, Serialize)]
pub struct Receipt {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reconciliation: Option<crate::sql::reconcile::Reconciliation>,
    pub identity: Identity,
    pub audit_id: String,
    pub verdict: &'static str,
    pub violations: Vec<String>,
    pub holds: Vec<String>,
    pub warnings: Vec<String>,
    pub fields: BTreeMap<String, Outcome>,
}
pub(crate) fn digest(value: impl Serialize) -> Result<String> {
    struct Writer(Sha256);
    impl std::io::Write for Writer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.update(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut writer = Writer(Sha256::new());
    serde_json::to_writer(&mut writer, &value)?;
    hex(&writer.0.finalize())
}
pub(crate) fn hex(bytes: &[u8]) -> Result<String> {
    let mut id = String::with_capacity(64);
    for byte in bytes {
        write!(id, "{byte:02x}")?;
    }
    Ok(id)
}
impl Contract {
    pub fn digest(&self) -> Result<String> {
        ensure!(
            (1..=32).contains(&self.fields.len()),
            "expected 1..32 fields"
        );
        ensure!(
            !self.limits.is_empty() && self.limits.keys().all(|s| !s.trim().is_empty()),
            "require at least one named independent check"
        );
        let mut names = BTreeSet::new();
        for f in &self.fields {
            f.policy.validate()?;
            ensure!(names.insert(&f.policy.series), "duplicate series");
            if let Some(x) = f.max_replacement_shape {
                ensure!(
                    self.mode == Mode::Replace && (0.0..=1.).contains(&x),
                    "invalid replacement limit"
                );
            }
        }
        digest(("sketchy-contract-v1", self))
    }
}

impl Receipt {
    pub(crate) fn check<'a>(&'a self, audit: &'a Audit, name: &str) -> Option<&'a u64> {
        audit
            .checks
            .get(name)
            .or_else(|| self.reconciliation.as_ref()?.checks.get(name))
    }
}

impl Audit {
    fn check_partitions(&self, receipt: &mut Receipt) -> Result<()> {
        let Some(expected) = &self.expected_partitions else {
            ensure!(
                self.partition_rows.is_none(),
                "partition counts require a manifest"
            );
            return Ok(());
        };
        let valid = |counts: &BTreeMap<String, u64>| {
            counts.len() <= 2048
                && counts.iter().all(|(key, n)| {
                    (1..=128).contains(&key.len())
                        && key.trim() == key
                        && !key.chars().any(char::is_control)
                        && *n <= MAX_EXACT
                })
        };
        ensure!(
            !expected.is_empty()
                && valid(expected)
                && self.expected_rows <= MAX_EXACT
                && expected.values().try_fold(0u64, |n, &m| n.checked_add(m))
                    == Some(self.expected_rows),
            "require 1..2048 named partitions with exact counts summing to expected_rows"
        );
        let Some(observed) = &self.partition_rows else {
            receipt.holds.push("missing partition counts".into());
            return Ok(());
        };
        ensure!(valid(observed), "invalid partition names or counts");
        for (key, target) in expected {
            match observed.get(key) {
                None => receipt
                    .holds
                    .push(format!("missing count for partition {key}")),
                Some(n) if n != target => receipt
                    .violations
                    .push(format!("partition {key} has {n} rows, expected {target}")),
                _ => (),
            }
        }
        for key in observed.keys().filter(|key| !expected.contains_key(*key)) {
            receipt
                .violations
                .push(format!("unexpected partition {key}"));
        }
        Ok(())
    }

    pub fn run(&self) -> Result<Receipt> {
        let r = &self.revision;
        ensure!(
            [
                &r.dataset,
                &r.scope,
                &r.base_revision,
                &r.candidate_revision,
                &r.candidate_digest
            ]
            .iter()
            .all(|v| !v.trim().is_empty()),
            "blank revision identity"
        );
        ensure!(
            r.base_revision != r.candidate_revision,
            "candidate must be a distinct revision"
        );
        let policy_digest = self.contract.digest()?;
        let reconciliation = self
            .reconciliation
            .as_ref()
            .map(|q| q.for_audit(self))
            .transpose()?;
        let mut result = Receipt {
            identity: Identity {
                reconciliation_plan_id: reconciliation.as_ref().map(|r| r.plan_id.clone()),
                revision: r.clone(),
                tick: self.tick,
                expected_rows: self.expected_rows,
                expected_partitions: self.expected_partitions.clone(),
                policy_digest,
            },
            reconciliation,
            audit_id: String::new(),
            verdict: "hold",
            violations: vec![],
            holds: vec![],
            warnings: vec![],
            fields: BTreeMap::new(),
        };
        self.check_partitions(&mut result)?;
        ensure!(
            self.profiles.keys().all(|k| self
                .contract
                .fields
                .iter()
                .any(|f| &f.policy.series == k)),
            "unexpected series"
        );
        ensure!(
            self.checks
                .keys()
                .all(|k| self.contract.limits.contains_key(k)),
            "unexpected check"
        );
        for (name, max) in &self.contract.limits {
            match result.check(self, name) {
                None => result.holds.push(match &result.reconciliation {
                    Some(r) if name == "reconciliation_errors" => {
                        format!("reconciliation unavailable ({})", r.status)
                    }
                    _ => format!("missing check {name}"),
                }),
                Some(n) if n > max => result
                    .violations
                    .push(format!("{name} has {n} violations, limit {max}")),
                _ => (),
            }
        }
        let mut published_rows = None;
        for f in &self.contract.fields {
            let p = &f.policy;
            let name = &p.series;
            let Some(set) = self.profiles.get(name) else {
                result.holds.push(format!("missing field {name}"));
                continue;
            };
            let w = &set.candidate;
            ensure!(
                w.tick == self.tick && w.series == *name && w.layout == p.layout,
                "candidate scope mismatch"
            );
            w.counts.validate(&p.layout)?;
            if !w.complete {
                result.holds.push(format!("{name} incomplete candidate"));
                continue;
            }
            if w.counts.rows() != self.expected_rows {
                result.violations.push(format!(
                    "{name} has {} rows, expected {}",
                    w.counts.rows(),
                    self.expected_rows
                ));
            }
            if w.counts.nulls > f.max_nulls {
                result.violations.push(format!(
                    "{name} null count {} exceeds {}",
                    w.counts.nulls, f.max_nulls
                ));
            }
            if w.counts.invalid > f.max_invalid {
                result.violations.push(format!(
                    "{name} invalid count {} exceeds {}",
                    w.counts.invalid, f.max_invalid
                ));
            }
            let replacement = match (self.contract.mode, &set.published) {
                (Mode::Append, None) => None,
                (Mode::Append, Some(_)) => {
                    anyhow::bail!("append has a published same-tick profile")
                }
                (Mode::Replace, Some(old)) if old.complete => {
                    ensure!(
                        old.series == *name && old.layout == p.layout && old.tick == self.tick,
                        "published scope mismatch"
                    );
                    let e = compare(&p.layout, &old.counts, 1, &w.counts)?;
                    if published_rows
                        .replace(old.counts.rows())
                        .is_some_and(|previous| previous != old.counts.rows())
                    {
                        result
                            .holds
                            .push(format!("{name} inconsistent published row totals"));
                    }
                    if let Some(limit) = f.max_replacement_shape {
                        if old.counts.valid() < p.min_rows || w.counts.valid() < p.min_rows {
                            result
                                .holds
                                .push(format!("{name} unsupported replacement comparison"));
                        } else if e.shape.is_none_or(|v| v - limit > 4. * f64::EPSILON) {
                            result
                                .holds
                                .push(format!("{name} replacement shape exceeded limit"));
                        }
                    }
                    Some(e)
                }
                (Mode::Replace, _) => {
                    result
                        .holds
                        .push(format!("{name} missing complete published comparison"));
                    None
                }
            };
            let mut m = Monitor::new(p.clone())?;
            for h in &set.history {
                m.observe(h.clone())?;
            }
            let d = m.observe(w.clone())?;
            if d.learning || d.evidence.is_none() || d.signals.iter().any(|s| s.value.is_none()) {
                result.holds.push(format!("{name} insufficient evidence"));
            }
            if d.gap {
                result.holds.push(format!("{name} preceding tick absent"));
            }
            if set.history.last().is_some_and(|h| !h.complete) {
                result
                    .holds
                    .push(format!("{name} preceding tick incomplete"));
            }
            if d.incident {
                result.holds.push(format!("{name} active incident"));
            }
            for s in d.signals.iter().filter(|s| s.breached) {
                let unit = if s.signal == crate::Signal::Volume {
                    "%"
                } else {
                    " percentage points"
                };
                let value = 100. * s.value.expect("a breached rule has a measurement");
                let threshold = 100. * s.threshold;
                let (mut measured, mut limit) = (format!("{value:.4}"), format!("{threshold:.4}"));
                if measured == limit || (threshold > 0. && limit == "0.0000") {
                    measured = format!("{value:e}");
                    limit = format!("{threshold:e}");
                }
                let reason = format!(
                    "{name} {:?} changed by {measured}{unit}, threshold {limit}{unit}",
                    s.signal
                );
                if f.hold_on_review || s.action == Action::Incident {
                    result.holds.push(reason);
                } else {
                    result.warnings.push(reason);
                }
            }
            result.fields.insert(
                name.clone(),
                Outcome {
                    seasonal: d,
                    replacement,
                },
            );
        }
        result.verdict = if !result.violations.is_empty() {
            "reject"
        } else if !result.holds.is_empty() {
            "hold"
        } else {
            "pass"
        };
        result.audit_id = digest(("sketchy-audit-v1", self, result.verdict))?;
        Ok(result)
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Recheck {
    pub audit: Audit,
    /// ID from a previously trusted receipt. This hash alone is not authorization.
    pub audit_id: String,
    /// Current state from the publisher, including its independently approved policy digest.
    pub current: Identity,
}
impl Recheck {
    pub fn run(self) -> Result<serde_json::Value> {
        let receipt = self.audit.run()?;
        ensure!(
            self.current.exact_counters(),
            "publisher counters must be exact JSON integers through 9007199254740991"
        );
        let mut holds = Vec::new();
        if self.current != receipt.identity {
            holds.push("output identity, comparison plan or policy changed");
        }
        if self.audit_id != receipt.audit_id {
            holds.push("retained audit ID differs from replay");
        }
        Ok(verification(receipt.verdict, holds))
    }
}

impl Identity {
    fn exact_counters(&self) -> bool {
        self.revision.base_generation <= MAX_EXACT
            && self.expected_rows <= MAX_EXACT
            && self.tick <= MAX_EXACT
            && self
                .expected_partitions
                .iter()
                .flat_map(|p| p.values())
                .all(|n| *n <= MAX_EXACT)
    }
}

// A caller following just the headline must never see a pass on a failed
// verification. Retain the original audit verdict as separate evidence.
fn verification(audit_verdict: &str, mut holds: Vec<&'static str>) -> serde_json::Value {
    let unchanged = holds.is_empty();
    let verdict = if !unchanged && audit_verdict == "pass" {
        "hold"
    } else {
        audit_verdict
    };
    if !unchanged {
        holds.push("obtain the current publisher requirements and a fresh audit");
    } else if verdict == "hold" {
        holds.push("incomplete audit, inspect the retained receipt");
    }
    let violations = if verdict == "reject" {
        vec!["replay rejected, compare this draft with the retained receipt"]
    } else {
        Vec::new()
    };
    serde_json::json!({
        "verdict":verdict, "audit_verdict":audit_verdict,
        "unchanged":unchanged,
        "eligible":verdict=="pass", "atomic_check_still_required":true,
        "holds":holds, "violations":violations,
    })
}

/// Public releases may span tables. The manifest comes from a trusted publisher.
/// A receipt describes a decision about one proposed catalog move.
#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Release {
    /// Optional bound sql_references request including final counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foreign_key: Option<crate::sql::reconcile::References>,
    /// Advance for every policy change, including revocation and restoration.
    /// Required for publisher verification. Unversioned audits remain inspectable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_generation: Option<u64>,
    pub base_commit: String,
    pub candidate_commit: String,
    /// Required output aliases mapped to the exact independently expected revisions.
    pub manifest: BTreeMap<String, Identity>,
    pub outputs: BTreeMap<String, Audit>,
    /// Independent cross-output constraints such as orphan keys or reconciliation.
    pub limits: BTreeMap<String, u64>,
    pub checks: BTreeMap<String, u64>,
}
#[derive(Serialize)]
pub(crate) struct ReleaseReceipt<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub foreign_key: Option<crate::sql::reconcile::ReferenceResult<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    policy_generation: Option<u64>,
    base_commit: &'a str,
    candidate_commit: &'a str,
    pub release_id: String,
    pub verdict: &'static str,
    pub violations: Vec<String>,
    pub holds: Vec<String>,
    pub receipts: BTreeMap<&'a str, Receipt>,
}

impl ReleaseReceipt<'_> {
    // The release ID commits the request and top-level verdict. Also bind
    // individual outcomes, including warnings, across engine revisions.
    pub(crate) fn fingerprint(&self) -> Result<String> {
        digest(("sketchy-release-receipt-v1", self))
    }
}

impl Release {
    pub fn run(&self) -> Result<serde_json::Value> {
        let receipt = self.evaluate()?;
        let mut value = serde_json::to_value(&receipt)?;
        value["receipt_digest"] = receipt.fingerprint()?.into();
        Ok(value)
    }

    pub(crate) fn evaluate(&self) -> Result<ReleaseReceipt<'_>> {
        ensure!(
            !self.base_commit.trim().is_empty()
                && !self.candidate_commit.trim().is_empty()
                && self.base_commit != self.candidate_commit,
            "invalid catalog revisions"
        );
        ensure!(
            (1..=32).contains(&self.manifest.len())
                && self.manifest.keys().all(|s| !s.trim().is_empty()),
            "invalid release manifest"
        );
        ensure!(
            !self.limits.is_empty() && self.limits.keys().all(|s| !s.trim().is_empty()),
            "missing cross-output contract"
        );
        ensure!(
            self.outputs.keys().all(|k| self.manifest.contains_key(k))
                && self.checks.keys().all(|k| self.limits.contains_key(k)),
            "unexpected output or check"
        );
        let mut receipts = BTreeMap::new();
        let mut holds = Vec::new();
        let mut violations = Vec::new();
        let mut scopes = BTreeSet::new();
        for (alias, expected) in &self.manifest {
            ensure!(
                scopes.insert((&expected.revision.dataset, &expected.revision.scope)),
                "duplicate dataset scope in manifest"
            );
            if let Some(audit) = self.outputs.get(alias) {
                let receipt = audit.run()?;
                if &receipt.identity != expected {
                    holds.push(format!("{alias} identity differs from manifest"));
                }
                match receipt.verdict {
                    "pass" => (),
                    "reject" => violations.push(format!("{alias} rejected")),
                    _ => holds.push(format!("{alias} held")),
                }
                receipts.insert(alias.as_str(), receipt);
            } else {
                holds.push(format!("{alias} absent"));
            }
        }
        let foreign_key = self
            .foreign_key
            .as_ref()
            .map(|q| q.for_release(self))
            .transpose()?;
        for (k, max) in &self.limits {
            match self
                .checks
                .get(k)
                .or_else(|| foreign_key.as_ref()?.checks.get(k.as_str()))
            {
                None => holds.push(format!("missing cross-output check {k}")),
                Some(n) if n > max => {
                    violations.push(format!("{k} has {n} violations, limit {max}"))
                }
                _ => (),
            }
        }
        let verdict = if !violations.is_empty() {
            "reject"
        } else if !holds.is_empty() {
            "hold"
        } else {
            "pass"
        };
        let release_id = digest(("sketchy-release-v1", self, verdict))?;
        Ok(ReleaseReceipt {
            foreign_key,
            policy_generation: self.policy_generation,
            base_commit: &self.base_commit,
            candidate_commit: &self.candidate_commit,
            release_id,
            verdict,
            violations,
            holds,
            receipts,
        })
    }
}

/// Current catalog and approved obligations from the publisher. The protected
/// receipt comes from the auditor. Never infer these from a draft at recheck.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReleaseExpectation {
    /// Required exactly when the publisher expects an attached foreign key query.
    pub foreign_key_plan_id: Option<String>,
    /// Publisher's current policy generation, never reused.
    pub policy_generation: u64,
    pub base_commit: String,
    pub candidate_commit: String,
    pub manifest: BTreeMap<String, Identity>,
    pub limits: BTreeMap<String, u64>,
    pub receipt_digest: String,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecheckRelease {
    pub release: Release,
    pub current: ReleaseExpectation,
}

const MAX_EXACT: u64 = (1u64 << 53) - 1;

impl RecheckRelease {
    pub fn run(&self) -> Result<serde_json::Value> {
        let receipt = self.release.evaluate()?;
        let pin = receipt.fingerprint()?;
        let expected = &self.current;
        // A binary64 client can collapse adjacent large integer generations
        // into one before the server even sees the publisher's current value.
        ensure!(
            expected.policy_generation <= MAX_EXACT
                && expected.limits.values().all(|&n| n <= MAX_EXACT)
                && expected.manifest.values().all(Identity::exact_counters),
            "publisher counters must be exact JSON integers through 9007199254740991"
        );
        let mut holds = Vec::new();
        for (matches, reason) in [
            (
                receipt.foreign_key.as_ref().map(|f| &f.plan_id)
                    == expected.foreign_key_plan_id.as_ref(),
                "foreign key query plan missing or changed",
            ),
            (
                self.release.policy_generation == Some(expected.policy_generation),
                "policy generation missing or changed",
            ),
            (
                self.release.base_commit == expected.base_commit,
                "base commit changed",
            ),
            (
                self.release.candidate_commit == expected.candidate_commit,
                "candidate commit changed",
            ),
            (
                self.release.manifest == expected.manifest,
                "output identities or policy digests changed",
            ),
            (
                self.release.limits == expected.limits,
                "cross-output contract changed",
            ),
            (
                pin == expected.receipt_digest,
                "retained receipt differs from replay",
            ),
        ] {
            if !matches {
                holds.push(reason);
            }
        }
        let mut result = verification(receipt.verdict, holds);
        result["retained_receipt_matches"] = (pin == expected.receipt_digest).into();
        result["replayed_receipt_digest"] = pin.into();
        Ok(result)
    }
}

#[test]
fn release_fingerprint_covers_the_decision_details() {
    let release: Release =
        serde_json::from_str(include_str!("../examples/wap/release.json")).unwrap();
    let mut receipt = release.evaluate().unwrap();
    let original = release.run().unwrap();
    receipt.receipts.get_mut("orders").unwrap().warnings.clear();
    assert_eq!(original["release_id"], receipt.release_id);
    assert_ne!(original["receipt_digest"], receipt.fingerprint().unwrap());
}
