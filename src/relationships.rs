//! Discover exact row relationships on one trusted slice and try to disprove
//! them on a second slice before looking for exceptions in a draft.
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

#[derive(Deserialize, JsonSchema)]
#[serde(untagged)]
enum Cell {
    Integer(i64),
    Category(String),
}
type Row = BTreeMap<String, Option<Cell>>;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Relationships {
    /// Trusted rows in order. First half for discovery, remainder for validation.
    history: Vec<Row>,
    /// Same columns and units. Use null for missing data and integers for exact arithmetic.
    current: Vec<Row>,
    /// Optional categorical [key, target] pairs. Skip the reverse inference
    /// only for these pairs. Specify at most one direction per pair.
    #[serde(default)]
    mapping_directions: Vec<[String; 2]>,
    /// Return violated rules first. Counts always cover every validated rule.
    #[serde(default)]
    offset: usize,
    /// Suggestions per page, default 12.
    #[schemars(range(min = 1, max = 128))]
    limit: Option<usize>,
}

#[derive(Serialize)]
struct Suggestion<'a> {
    kind: &'static str,
    columns: Vec<&'a str>,
    training_support: usize,
    validation_support: usize,
    violations: usize,
    unsupported: usize,
    /// Zero-based offsets, never cell values.
    first_violations: Vec<usize>,
}

struct Search<'a> {
    split: usize,
    end: usize,
    total: usize,
    proposed: usize,
    affected: Vec<bool>,
    suggestions: Vec<Suggestion<'a>>,
}

impl<'a> Search<'a> {
    fn consider(
        &mut self,
        kind: &'static str,
        columns: &[&'a str],
        informative: impl Fn(Range<usize>) -> bool,
        check: impl Fn(usize) -> Option<bool>,
    ) {
        let support = |part: Range<usize>| {
            let mut n = 0;
            for i in part.clone() {
                match check(i) {
                    Some(false) => return None,
                    Some(true) => n += 1,
                    None => {}
                }
            }
            (n * 5 >= part.len() * 4 && informative(part)).then_some(n)
        };
        let Some(training_support) = support(0..self.split) else {
            return;
        };
        self.proposed += 1;
        let Some(validation_support) = support(self.split..self.end) else {
            return;
        };
        let mut result = Suggestion {
            kind,
            columns: columns.to_vec(),
            training_support,
            validation_support,
            violations: 0,
            unsupported: 0,
            first_violations: vec![],
        };
        for i in self.end..self.total {
            match check(i) {
                Some(false) => {
                    self.affected[i - self.end] = true;
                    result.violations += 1;
                    if result.first_violations.len() < 5 {
                        result.first_violations.push(i - self.end);
                    }
                }
                None => result.unsupported += 1,
                Some(true) => {}
            }
        }
        self.suggestions.push(result);
    }
}

// A dictionary learned on the first half must also predict later rows.
// Unique identifiers and almost-constant targets give misleading evidence.
fn mapping<'a>(
    search: &mut Search<'a>,
    a: &'a str,
    b: &'a str,
    x: &[Option<&str>],
    y: &[Option<&str>],
) {
    let mut dictionary = BTreeMap::new();
    for (k, v) in x[..search.split].iter().zip(y) {
        if let (&Some(k), &Some(v)) = (k, v) {
            let entry = dictionary.entry(k).or_insert((v, 0_usize));
            if entry.0 != v {
                return;
            }
            entry.1 += 1;
        }
    }
    dictionary.retain(|_, (_, n)| *n >= 3);
    if dictionary.len() < 2 {
        return;
    }
    let pair = |i: usize| Some((dictionary.get(x[i]?)?.0, y[i]?));
    search.consider(
        "mapping",
        &[a, b],
        |part| {
            let mut counts = BTreeMap::new();
            let mut n = 0;
            for (_, v) in part.filter_map(pair) {
                *counts.entry(v).or_insert(0) += 1;
                n += 1;
            }
            counts.values().all(|c| c * 10 <= 9 * n)
        },
        |i| pair(i).map(|(expected, v)| expected == v),
    );
}

type Numbers = Vec<Option<i64>>;
fn arithmetic<'a>(s: &mut Search<'a>, numbers: &[(&'a str, Numbers)]) {
    for &(a, ref x) in numbers {
        for &(b, ref y) in numbers {
            if a == b {
                continue;
            }
            // Do not suggest an order simply because the units have disjoint ranges.
            s.consider(
                "less_or_equal",
                &[a, b],
                |part| {
                    // Break the pairing. At least one in ten combinations
                    // must violate the order, or it mostly reflects scale.
                    let pairs = part.filter_map(|i| Some((x[i]?, y[i]?)));
                    let mut right = pairs.clone().map(|(_, v)| v).collect::<Vec<_>>();
                    right.sort_unstable();
                    let mut strict = false;
                    let inversions = pairs
                        .map(|(v, w)| {
                            strict |= v < w;
                            right.partition_point(|&other| other < v)
                        })
                        .sum::<usize>();
                    strict && 10 * inversions >= right.len() * right.len()
                },
                |i| Some(x[i]? <= y[i]?),
            );
        }
    }
    // At most 16 numeric columns. Enumerate each unordered group of up to
    // four inputs once. The final column always names the predicted result.
    let varying: Vec<_> = numbers
        .iter()
        .filter(|(_, x)| {
            let mut seen = BTreeSet::new();
            x[..s.split].iter().flatten().any(|v| {
                seen.insert(*v);
                seen.len() >= 3
            })
        })
        .collect();
    for mask in 1u32..(1u32 << varying.len()) {
        let n = mask.count_ones() as usize;
        if !(2..=4).contains(&n) || n >= varying.len() {
            continue;
        }
        let terms: Vec<_> = varying
            .iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, c)| *c)
            .collect();
        for (j, (name, target)) in varying.iter().enumerate() {
            if mask & (1 << j) != 0 {
                continue;
            }
            let mut names: Vec<_> = terms.iter().map(|c| c.0).collect();
            names.push(name);
            for kind in ["sum", "product"] {
                if kind == "product" && n != 2 {
                    continue;
                }
                s.consider(
                    kind,
                    &names,
                    |part| informative(&terms, target, part, kind == "sum"),
                    |i| {
                        let expected = i128::from(target[i]?);
                        let mut value = i128::from(terms[0].1[i]?);
                        for (_, x) in &terms[1..] {
                            let next = i128::from(x[i]?);
                            if kind == "sum" {
                                value += next;
                            } else {
                                value *= next;
                            }
                        }
                        Some(value == expected)
                    },
                );
            }
        }
    }
}

// Every term must vary on the same complete rows. Reject identities padded
// with terms that always cancel, e.g. earned + tax - tax = earned.
fn informative(
    terms: &[&(&str, Numbers)],
    target: &Numbers,
    part: Range<usize>,
    sum: bool,
) -> bool {
    let n = terms.len();
    let mut combined = 0;
    let mut distinct: Vec<BTreeSet<i64>> = vec![BTreeSet::new(); n + 1];
    let mut subsets: Vec<_> = (1u32..(1 << n) - 1)
        .filter(|m| m.count_ones() >= 2)
        .collect();
    for i in part {
        let Some(total) = target[i] else {
            continue;
        };
        if terms.iter().any(|(_, x)| x[i].is_none()) {
            continue;
        }
        let mut values = [0i128; 4];
        for (j, (_, x)) in terms.iter().enumerate() {
            let v = x[i].unwrap();
            values[j] = i128::from(v);
            if distinct[j].len() < 3 {
                distinct[j].insert(v);
            }
        }
        if distinct[n].len() < 3 {
            distinct[n].insert(total);
        }
        // With one active term per row, max and sum can be identical.
        // Require repeated examples where copying any one input fails.
        if !values[..n].contains(&i128::from(total)) {
            combined += 1;
        }
        subsets.retain(|m| {
            (0..n)
                .filter(|k| *m & (1 << k) != 0)
                .map(|k| values[k])
                .sum::<i128>()
                == 0
        });
        if (!sum || combined >= 2) && subsets.is_empty() && distinct.iter().all(|s| s.len() >= 3) {
            return true;
        }
    }
    false
}

impl Relationships {
    pub fn run(self) -> Result<serde_json::Value> {
        let limit = self.limit.unwrap_or(12);
        ensure!((1..=128).contains(&limit), "expected 1..128 suggestions");
        let end = self.history.len();
        let n = end + self.current.len();
        ensure!(
            (64..=8192).contains(&end) && (1..=8192).contains(&self.current.len()),
            "expected 64..8192 history rows and 1..8192 current rows"
        );
        let names = self.history[0]
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>();
        ensure!(
            (2..=16).contains(&names.len())
                && n * names.len() <= 131072
                && names.iter().all(|s| !s.trim().is_empty() && s.len() <= 96),
            "expected 2..16 named columns and at most 131072 cells"
        );
        let rows = self.history.iter().chain(&self.current);
        ensure!(
            rows.clone()
                .all(|r| r.keys().map(String::as_str).eq(names.iter().copied())),
            "every row must have the same columns"
        );
        let mut search = Search {
            split: end / 2,
            end,
            total: n,
            proposed: 0,
            affected: vec![false; n - end],
            suggestions: vec![],
        };
        let mut numbers = vec![];
        let mut categories = vec![];
        let mut presence = vec![];
        for &name in &names {
            let cells = rows.clone().map(|r| r[name].as_ref());
            let mut ints = vec![None; n];
            let mut strings = vec![None; n];
            let mut present = vec![false; n];
            for (i, value) in cells.enumerate() {
                present[i] = value.is_some();
                match value {
                    Some(Cell::Integer(v)) => ints[i] = Some(*v),
                    Some(Cell::Category(v)) => {
                        ensure!(
                            !v.is_empty() && v.len() <= 256,
                            "use nonempty categories up to 256 bytes or null"
                        );
                        strings[i] = Some(v.as_str());
                    }
                    None => {}
                }
            }
            ensure!(
                !ints.iter().any(Option::is_some) || !strings.iter().any(Option::is_some),
                "column type changed"
            );
            if ints[..search.split].iter().any(Option::is_some) {
                numbers.push((name, ints));
            }
            if strings[..search.split].iter().any(Option::is_some) {
                categories.push((name, strings));
            }
            presence.push((name, present));
        }
        for (a, x) in &presence {
            for (b, y) in &presence {
                if a < b {
                    search.consider(
                        "same_nulls",
                        &[a, b],
                        |part| {
                            let present = x[part.clone()].iter().filter(|&&v| v).count();
                            present >= 4 && part.len() - present >= 4
                        },
                        |i| Some(x[i] == y[i]),
                    );
                }
            }
        }
        // A one-to-one sample cannot tell us which side is the key.
        // Keep exploring other pairs and make any missing support explicit.
        let mut directions = BTreeSet::new();
        for [key, target] in &self.mapping_directions {
            let (a, b) = (key.as_str(), target.as_str());
            ensure!(
                a != b
                    && [a, b]
                        .iter()
                        .all(|k| names.contains(k) && !numbers.iter().any(|(name, _)| name == k)),
                "mapping directions require distinct categorical columns"
            );
            ensure!(
                !directions.contains(&(b, a)) && directions.insert((a, b)),
                "specify at most one direction per pair"
            );
        }
        let mut unverified = directions.clone();
        for (a, x) in &categories {
            for (b, y) in &categories {
                if a != b && !directions.contains(&(*b, *a)) {
                    let prior = search.suggestions.len();
                    mapping(&mut search, a, b, x, y);
                    if search.suggestions.len() > prior {
                        unverified.remove(&(*a, *b));
                    }
                }
            }
        }
        arithmetic(&mut search, &numbers);
        let violated = search
            .suggestions
            .iter()
            .filter(|r| r.violations > 0)
            .count();
        let incomplete = search
            .suggestions
            .iter()
            .filter(|r| r.unsupported > 0)
            .count();
        let status = if violated > 0 {
            "review"
        } else if incomplete > 0 || !unverified.is_empty() || search.suggestions.is_empty() {
            "inconclusive"
        } else {
            "no_exceptions"
        };
        let total = search.suggestions.len();
        ensure!(self.offset <= total, "offset exceeds available suggestions");
        // Keep ordering independent of map insertion order. Show unsupported
        // rules before intact ones so missing coverage is not buried.
        search.suggestions.sort_by_key(|r| {
            (
                std::cmp::Reverse(r.violations),
                std::cmp::Reverse(r.unsupported),
            )
        });
        let next = (self.offset + limit).min(total);
        let mut report = serde_json::json!({"advisory_only":true,"status":status,
            "offset":self.offset,"remaining":total-next,"next_offset":(next<total).then_some(next),
            "training_rows":search.split,"validation_rows":end-search.split,"current_rows":n-end,
            "proposed":search.proposed,"validated":search.suggestions.len(),
            "affected_rows":search.affected.iter().filter(|v|**v).count(),
            "violated":violated,"incomplete":incomplete,"suggestions":&search.suggestions[self.offset..next]});
        if !directions.is_empty() {
            report["mapping_directions"] = serde_json::json!(directions);
            report["unverified_directions"] = serde_json::json!(unverified);
        }
        Ok(report)
    }
}
