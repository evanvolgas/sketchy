//! Challenge the evidence for a specific WAP release. A caller-supplied
//! dependency graph can expose overlap but cannot establish independence.
use crate::wap::{Release, digest};
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

type Graph = BTreeMap<String, Option<Vec<String>>>;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Investigation {
    release: Release,
    /// Fingerprint of the full result from an independently retained audit_release receipt.
    receipt_digest: String,
    /// Every output alias and referenced node. [] asserts a source, null means unknown.
    parents: Graph,
    /// Output alias → required local check → comparison source in parents.
    #[serde(default)]
    references: BTreeMap<String, BTreeMap<String, String>>,
}

// Bound the graph before computing transitive closure. Keep the node itself
// so a reference derived from the checked output is visibly circular evidence.
fn normalize(graph: &mut Graph) -> Result<()> {
    ensure!(
        (1..=128).contains(&graph.len())
            && graph.values().flatten().map(Vec::len).sum::<usize>() <= 512,
        "expected 1..128 nodes and at most 512 dependencies"
    );
    for (name, inputs) in graph.iter_mut() {
        ensure!(
            !name.is_empty()
                && name.len() <= 128
                && name.trim() == name
                && !name.chars().any(char::is_control),
            "invalid node name"
        );
        if let Some(list) = inputs {
            list.sort_unstable();
            ensure!(list.windows(2).all(|p| p[0] != p[1]), "duplicate parent");
        }
    }
    Ok(())
}

fn closure(graph: &Graph) -> Result<BTreeMap<&str, BTreeSet<&str>>> {
    let mut seen = BTreeMap::<&str, BTreeSet<&str>>::new();
    while seen.len() < graph.len() {
        let prior = seen.len();
        for (name, inputs) in graph.iter() {
            let parents = inputs.as_deref().unwrap_or_default();
            if seen.contains_key(name.as_str())
                || parents.iter().any(|p| !seen.contains_key(p.as_str()))
            {
                continue;
            }
            let mut all = BTreeSet::from([name.as_str()]);
            for p in parents {
                all.extend(&seen[p.as_str()]);
            }
            seen.insert(name, all);
        }
        ensure!(seen.len() > prior, "cycle or undeclared parent");
    }
    Ok(seen)
}

impl Investigation {
    pub(crate) fn run(mut self) -> Result<Value> {
        let receipt = self.release.evaluate()?;
        ensure!(
            receipt.fingerprint()? == self.receipt_digest,
            "recomputed release differs from the retained decision or its evidence"
        );
        normalize(&mut self.parents)?;
        let upstream = closure(&self.parents)?;
        let mut reached = BTreeSet::<&str>::new();
        let mut statuses = BTreeMap::new();
        let mut findings = BTreeMap::new();
        for (alias, expected) in &self.release.manifest {
            let name = alias.as_str();
            let Some(inputs) = upstream.get(name) else {
                anyhow::bail!("missing output lineage")
            };
            reached.extend(inputs);
            let status = match receipt.receipts.get(name) {
                None => "absent",
                Some(r) if &r.identity != expected => "identity_mismatch",
                Some(r) if r.verdict == "pass" && !r.warnings.is_empty() => "warning",
                Some(r) => r.verdict,
            };
            statuses.insert(name, status);
            if let Some(r) = receipt.receipts.get(name).filter(|_| status != "pass") {
                findings.insert(
                    name,
                    json!({"verdict":r.verdict, "warnings":r.warnings,
                    "holds":r.holds, "violations":r.violations}),
                );
            }
        }
        let mut comparisons = vec![];
        for (alias, checks) in &self.references {
            let name = alias.as_str();
            let Some(audit) = self.release.outputs.get(name) else {
                anyhow::bail!("reference requires an audited output")
            };
            ensure!(!checks.is_empty(), "empty reference list");
            for (check, source) in checks {
                ensure!(comparisons.len() < 128, "at most 128 references");
                let Some(limit) = audit.contract.limits.get(check) else {
                    anyhow::bail!("unknown check")
                };
                let Some(rhs) = upstream.get(source.as_str()) else {
                    anyhow::bail!("undeclared reference")
                };
                reached.extend(rhs);
                let lhs = &upstream[name];
                let shared = lhs.intersection(rhs).collect::<Vec<_>>();
                let unknown = lhs
                    .union(rhs)
                    .filter(|&n| self.parents[*n].is_none())
                    .collect::<Vec<_>>();
                // An in-release source is useful only for the exact revision under review.
                let unresolved = rhs
                    .iter()
                    .copied()
                    .filter(|id| {
                        matches!(
                            statuses.get(id),
                            Some(&"identity_mismatch" | &"absent" | &"reject" | &"hold")
                        )
                    })
                    .collect::<Vec<_>>();
                let overlap = if !shared.is_empty() {
                    "shared_inputs"
                } else if !unknown.is_empty() || !unresolved.is_empty() {
                    "unknown"
                } else {
                    "no_declared_overlap"
                };
                let observed = receipt.receipts[name].check(audit, check);
                let result = match observed {
                    _ if statuses[name] == "identity_mismatch" => "identity_mismatch",
                    None => "missing",
                    Some(n) if n > limit => "failed",
                    _ if !unresolved.is_empty() => "unresolved_reference",
                    _ => "passed",
                };
                comparisons.push(json!({"output":name,"check":check,"source":source,"result":result,
                    "violations":observed,"limit":limit,"lineage":overlap,"shared_inputs":shared,"unknown_inputs":unknown,"unresolved_outputs":unresolved}));
            }
        }
        ensure!(reached.len() == upstream.len(), "unrelated node in lineage");
        let mut common_inputs = BTreeMap::new();
        for node in upstream.keys() {
            let mut changed = vec![];
            let mut quiet = vec![];
            let mut unresolved = vec![];
            for (&name, &status) in &statuses {
                if !upstream[name].contains(node) {
                    continue;
                }
                match status {
                    "pass" => quiet.push(name),
                    "warning" | "reject" => changed.push(name),
                    _ => unresolved.push(name),
                }
            }
            if (!changed.is_empty() || !unresolved.is_empty())
                && changed.len() + quiet.len() + unresolved.len() >= 2
            {
                common_inputs.insert(
                    node,
                    json!({"flagged":changed,"quiet":quiet,"unresolved":unresolved}),
                );
            }
        }
        let id = digest((
            "sketchy-investigation-v1",
            &self.receipt_digest,
            &self.parents,
            &self.references,
        ))?;
        Ok(
            json!({"advisory_only":true,"investigation_id":id,"release_id":receipt.release_id,"receipt_digest":self.receipt_digest,
            "release_verdict":receipt.verdict,"violations":receipt.violations,"holds":receipt.holds,
            "outputs":statuses,"findings":findings,"comparisons":comparisons,"common_inputs":common_inputs,
            "limitations":"Only listed comparison sources are traced. Declared lineage cannot prove independence, root cause, authorization or publication."}),
        )
    }
}
