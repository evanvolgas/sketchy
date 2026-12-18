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
            if a > b {
                continue;
            }
            for &(c, ref z) in numbers {
                if c == a || c == b {
                    continue;
                }
                // i64 products and sums fit in i128, including negative returns.
                for kind in ["sum", "product"] {
                    s.consider(
                        kind,
                        &[a, b, c],
                        |part| {
                            let mut distinct = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
                            for i in part {
                                if let (Some(u), Some(v), Some(w)) = (x[i], y[i], z[i]) {
                                    for (set, t) in distinct.iter_mut().zip([u, v, w]) {
                                        set.insert(t);
                                    }
                                    if distinct.iter().all(|set| set.len() >= 3) {
                                        return true;
                                    }
                                }
                            }
                            false
                        },
                        |i| {
                            let (u, v) = (i128::from(x[i]?), i128::from(y[i]?));
                            let expected = if kind == "sum" { u + v } else { u * v };
                            Some(expected == i128::from(z[i]?))
                        },
                    );
                }
            }
        }
    }
}

impl Relationships {
    pub fn run(self) -> Result<serde_json::Value> {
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
        for (a, x) in &categories {
            for (b, y) in &categories {
                if a != b {
                    mapping(&mut search, a, b, x, y);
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
        } else if incomplete > 0 || search.suggestions.is_empty() {
            "inconclusive"
        } else {
            "no_exceptions"
        };
        Ok(serde_json::json!({"advisory_only":true,"status":status,
            "training_rows":search.split,"validation_rows":end-search.split,"current_rows":n-end,
            "proposed":search.proposed,"validated":search.suggestions.len(),
            "violated":violated,"incomplete":incomplete,"suggestions":search.suggestions}))
    }
}
