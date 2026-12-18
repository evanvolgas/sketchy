//! A read-only release summary. Retain the decision and bounded explanations
//! without keeping profiles or the original release in memory.
use crate::wap::Release;
use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Query {
    /// Exact manifest alias. Omit for all outputs and cross-output checks.
    pub output: Option<String>,
    /// Zero-based position within this selection.
    #[serde(default)]
    pub offset: usize,
    /// Reasons per page, 1–20. Defaults to five.
    #[schemars(range(min = 1, max = 20))]
    pub limit: Option<usize>,
    /// Required when offset > 0. Pin to the initial receipt_digest.
    pub receipt_digest: Option<String>,
}

const SEVERITY: [&str; 3] = ["reject", "hold", "warning"];

struct Reason {
    text: String,
    truncated: bool,
    check: Option<(Option<u64>, u64)>,
}

impl Reason {
    fn render(&self, severity: &str) -> Value {
        let mut value = json!({"severity":severity,"reason":self.text,"truncated":self.truncated});
        if let Some((reported, limit)) = self.check {
            value["reported"] = json!(reported);
            value["limit"] = json!(limit);
        }
        value
    }
}

// Keep both ends. A shared prefix often hides the revision or measured count.
// Bound the serialized size, including JSON escapes, on UTF-8 boundaries.
fn excerpt(text: &str, budget: usize) -> Reason {
    fn cost(c: char) -> usize {
        match c {
            '"' | '\\' => 2,
            c if c.is_control() => 6,
            _ => c.len_utf8(),
        }
    }
    fn fit(chars: impl Iterator<Item = char>, mut bytes: usize) -> usize {
        chars
            .take_while(|&c| {
                if cost(c) > bytes {
                    return false;
                }
                bytes -= cost(c);
                true
            })
            .map(char::len_utf8)
            .sum()
    }
    let truncated = fit(text.chars(), budget) < text.len();
    let text = if truncated {
        let side = (budget - '…'.len_utf8()) / 2;
        let prefix = fit(text.chars(), side);
        let suffix = fit(text.chars().rev(), side);
        format!("{}…{}", &text[..prefix], &text[text.len() - suffix..])
    } else {
        text.to_owned()
    };
    Reason {
        text,
        truncated,
        check: None,
    }
}

struct Section {
    status: &'static str,
    reasons: [Vec<Reason>; 3],
}

impl Section {
    fn counts(&self) -> [usize; 3] {
        self.reasons.each_ref().map(Vec::len)
    }
}

fn counts([violations, holds, warnings]: [usize; 3]) -> Value {
    json!({"violations":violations,"holds":holds,"warnings":warnings})
}

pub struct Brief {
    verdict: &'static str,
    release_id: String,
    receipt_digest: String,
    identity: Value,
    cross: Section,
    foreign_key_status: Option<&'static str>,
    outputs: BTreeMap<String, Section>,
}

impl Brief {
    pub fn new(release: &Release) -> Result<Self> {
        let receipt = release.evaluate()?;
        let mut outputs = BTreeMap::new();
        for (name, expected) in &release.manifest {
            ensure!(
                name.len() <= 128 && name.trim() == name && !name.chars().any(char::is_control),
                "expected output aliases up to 128 bytes without surrounding whitespace or controls"
            );
            // Reserve room for the exact alias on each line of a five-reason page.
            let budget = 144.min(288 - serde_json::to_string(name)?.len());
            let mut reasons: [Vec<Reason>; 3] = Default::default();
            let status = if let Some(r) = receipt.receipts.get(name.as_str()) {
                let status = if &r.identity != expected {
                    reasons[1].push(excerpt("identity differs from manifest", budget));
                    "identity_mismatch"
                } else if r.verdict == "pass" && !r.warnings.is_empty() {
                    "warning"
                } else {
                    r.verdict
                };
                for (dst, src) in reasons
                    .iter_mut()
                    .zip([&r.violations, &r.holds, &r.warnings])
                {
                    dst.extend(src.iter().map(|s| excerpt(s, budget)));
                }
                status
            } else {
                reasons[1].push(excerpt("required output absent", budget));
                "absent"
            };
            outputs.insert(name.clone(), Section { status, reasons });
        }
        // Skip generic "output held/rejected" messages already expanded above.
        let mut cross = Section {
            status: receipt.verdict,
            reasons: Default::default(),
        };
        for (check, limit) in &release.limits {
            let count = release
                .checks
                .get(check)
                .or_else(|| receipt.foreign_key.as_ref()?.checks.get(check.as_str()))
                .copied();
            let (index, text) = match count {
                None => (1, format!("missing cross-output check {check}")),
                Some(n) if n > *limit => (0, format!("{check} has {n} violations, limit {limit}")),
                _ => continue,
            };
            let mut reason = excerpt(&text, 144);
            reason.check = Some((count, *limit));
            cross.reasons[index].push(reason);
        }
        let base = excerpt(&release.base_commit, 64);
        let candidate = excerpt(&release.candidate_commit, 64);
        Ok(Self {
            verdict: receipt.verdict,
            receipt_digest: receipt.fingerprint()?,
            release_id: receipt.release_id,
            identity: json!({"policy_generation":release.policy_generation,"base_commit":base.text,"candidate_commit":candidate.text,
                "truncated":base.truncated || candidate.truncated}),
            cross,
            foreign_key_status: receipt.foreign_key.as_ref().map(|r| r.status),
            outputs,
        })
    }

    pub fn read(&self, query: Query) -> Result<Value> {
        let limit = query.limit.unwrap_or(5);
        ensure!((1..=20).contains(&limit), "expected limit from 1 to 20");
        ensure!(
            query.offset == 0 || query.receipt_digest.is_some(),
            "use the first page receipt_digest to continue"
        );
        ensure!(
            query
                .receipt_digest
                .as_ref()
                .is_none_or(|s| s == &self.receipt_digest),
            "receipt digest differs from snapshot"
        );
        let mut all = self.cross.counts();
        for output in self.outputs.values() {
            for (sum, n) in all.iter_mut().zip(output.counts()) {
                *sum += n;
            }
        }
        let mut cross = counts(self.cross.counts());
        if let Some(status) = self.foreign_key_status {
            cross["foreign_key_status"] = json!(status);
        }
        let mut sections = vec![];
        let (output, total) = if let Some(name) = query.output.as_deref() {
            let section = self.outputs.get(name).context("unknown output alias")?;
            sections.push((Some(name), section));
            if let Some((i, reason)) = self
                .cross
                .reasons
                .iter()
                .enumerate()
                .find_map(|(i, v)| v.first().map(|r| (i, r)))
            {
                cross["first"] = reason.render(SEVERITY[i]);
            }
            (
                json!({"name":name,"status":section.status,"counts":counts(section.counts())}),
                section.counts().iter().sum::<usize>(),
            )
        } else {
            sections.push((None, &self.cross));
            sections.extend(self.outputs.iter().map(|(k, v)| (Some(k.as_str()), v)));
            (Value::Null, all.iter().sum())
        };
        ensure!(query.offset <= total, "offset exceeds number of reasons");
        let mut skip = query.offset;
        let mut reasons = vec![];
        for (i, severity) in SEVERITY.iter().enumerate() {
            for (name, section) in &sections {
                let group = &section.reasons[i];
                reasons.extend(
                    group
                        .iter()
                        .skip(skip)
                        .take(limit - reasons.len())
                        .map(|r| {
                            let mut item = r.render(severity);
                            item["output"] = json!(name);
                            // A local failure can precede its manifest hold by several pages.
                            if output.is_null() && section.status == "identity_mismatch" {
                                item["identity_mismatch"] = true.into();
                            }
                            item
                        }),
                );
                skip = skip.saturating_sub(group.len());
            }
        }
        let end = query.offset + reasons.len();
        let action = match self.verdict {
            "reject" => "Fix violations and audit the full release again.",
            "hold" => "Resolve holds and audit the full release again.",
            _ if all[2] > 0 => {
                "Review warnings and verify approval and current revisions before publishing."
            }
            _ => "Verify approval and current revisions before publishing.",
        };
        Ok(json!({
            "snapshot_only":true,"checks_and_limits":"supplied by the job, unverified","verdict":self.verdict,"receipt_digest":self.receipt_digest,
            "release_id":self.release_id,"identity":self.identity,"next_action":action,
            "outputs":self.outputs.len(),"counts":counts(all),"cross_output":cross,"output":output,
            "total":total,"offset":query.offset,"remaining":total-end,
            "next_offset":(end<total).then_some(end),"reasons":reasons
        }))
    }
}
