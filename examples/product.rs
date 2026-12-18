//! An exploratory follow-up to retail.rs. Frozen product-level medians,
//! computed only from the first four months and never sent to the detector.
use anyhow::{Context, Result, ensure};
use calamine::{DataType, Reader, Xlsx, open_workbook};
use sketchy::{Counts, Layout, Monitor, Policy, Window};
use std::collections::HashMap;
const START: usize = 121;
const AUG: usize = 243;
const FOLDS: usize = 6;
#[derive(Default)]
struct Day {
    total: u64,
    unsupported: u64,
    high: u64,
    changed: [u64; FOLDS],
    extra: [u64; FOLDS],
}
fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .context("provide Online Retail.xlsx")?;
    let mut book: Xlsx<_> = open_workbook(path)?;
    let earlier = std::env::args().nth(2).as_deref() == Some("--earlier");
    let (sheet_name, origin, end) = if earlier {
        ("Year 2009-2010", 40148, 365)
    } else {
        ("Online Retail", 40513, 373)
    };
    let sheet = book.worksheet_range(sheet_name)?;
    ensure!(sheet.width() == 8 && sheet.height() > 500000);
    let lines = || {
        sheet.rows().skip(1).map(|row| {
            let tick = row[4].get_datetime().unwrap().as_f64() as usize - origin;
            (
                tick,
                row[1].to_string(),
                row[5].as_f64().unwrap(),
                row[0].to_string(),
            )
        })
    };
    let mut history = HashMap::<String, Vec<f64>>::new();
    for (tick, sku, price, _) in lines() {
        if (1..START).contains(&tick) && price > 0. {
            history.entry(sku).or_default().push(price);
        }
    }
    let medians: HashMap<_, _> = history
        .into_iter()
        .filter(|(_, v)| v.len() >= 10)
        .map(|(s, mut v)| {
            v.sort_unstable_by(f64::total_cmp);
            (s, v[(v.len() - 1) / 2])
        })
        .collect();
    let mut days: Vec<Day> = (0..end).map(|_| Day::default()).collect();
    let mut raw: Vec<Day> = (0..end).map(|_| Day::default()).collect();
    for (tick, sku, price, invoice) in lines() {
        if !(START..end).contains(&tick) {
            continue;
        }
        let bucket = invoice.bytes().fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        }) % 100;
        let day = &mut days[tick];
        day.total += 1;
        let fold = bucket as usize / 2;
        if fold < FOLDS && price != 0. {
            day.changed[fold] += 1;
        }
        let other = &mut raw[tick];
        other.total += 1;
        other.changed = day.changed;
        other.high += u64::from(price >= 100.);
        if fold < FOLDS && price < 100. && price * 100. >= 100. {
            other.extra[fold] += 1;
        }
        if let Some(m) = medians.get(&sku) {
            let high = price >= 20. * m;
            day.high += u64::from(high);
            if fold < FOLDS && !high && price * 100. >= 20. * m {
                day.extra[fold] += 1;
            }
        } else {
            day.unsupported += 1;
        }
    }
    let holdout = &days[AUG..];
    let volume = holdout.iter().map(|d| d.total).sum::<u64>();
    let unknown = holdout.iter().map(|d| d.unsupported).sum::<u64>();
    println!(
        "reference_products={} holdout_lines={volume} no_reference={unknown}",
        medians.len()
    );
    if earlier {
        evaluate(&days, true, false, &[0.002])?;
        evaluate(&raw, false, false, &[0.002])?;
        evaluate(&raw, false, true, &[0.005])?;
    } else {
        evaluate(&days, true, false, &[0.001, 0.002, 0.005])?;
    }
    Ok(())
}

fn evaluate(days: &[Day], relative: bool, hybrid: bool, limits: &[f64]) -> Result<()> {
    let layout = Layout {
        column: if relative { "relative_price" } else { "price" }.into(),
        cuts: vec![if relative { 20. } else { 100. }],
        levels: vec![],
    };
    let series = if relative {
        "retail.relative_price.v1"
    } else {
        "retail.price.v1"
    };
    let make = |i: usize, extra: u64| {
        let d = &days[i];
        Window {
            series: series.into(),
            tick: i as u64,
            complete: d.total > 0,
            layout: layout.clone(),
            counts: Counts {
                bins: vec![d.total - d.high - d.unsupported - extra, d.high + extra],
                invalid: d.unsupported,
                nulls: 0,
            },
        }
    };
    for &limit in limits {
        let (train, period, open, urgent) = if hybrid {
            (8, 7, 2, Some(0.01))
        } else {
            (30, 1, 1, None)
        };
        let policy: Policy = serde_json::from_value(serde_json::json!({
            "series":series,"layout":layout,"period":period,"train":train,"min_rows":200,
            "open_after":open,"close_after":2,"rules":[{"signal":"tail","threshold":limit,"urgent_threshold":urgent,"action":"incident"}]
        }))?;
        let mut monitor = Monitor::new(policy.clone())?;
        let mut hits = [0; FOLDS];
        let mut total = [0; FOLDS];
        let (mut opens, mut active, mut available) = (0, 0, 0);
        for (i, day) in days.iter().enumerate().skip(START) {
            let d = monitor.observe(make(i, 0))?;
            if i < AUG {
                continue;
            }
            let opened = d.transition.as_deref() == Some("opened");
            opens += usize::from(opened);
            active += usize::from(d.incident);
            available += usize::from(d.evidence.is_some() && d.signals[0].value.is_some());
            for fold in 0..FOLDS {
                if day.changed[fold] == 0 {
                    continue;
                }
                total[fold] += 1;
                if opened || day.extra[fold] == 0 {
                    continue;
                }
                let mut counterfactual = Monitor::new(policy.clone())?;
                for t in START..i {
                    counterfactual.observe(make(t, 0))?;
                }
                let altered = counterfactual.observe(make(i, day.extra[fold]))?;
                hits[fold] += usize::from(altered.transition.as_deref() == Some("opened"));
            }
        }
        println!(
            "relative={relative} hybrid={hybrid} threshold={limit} open={opens} active={active} available={available} hits={hits:?} exposed={total:?}"
        );
    }
    Ok(())
}
