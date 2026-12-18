//! Bounded local CSV profiling. Only the trusted prefix may choose the cuts.
use super::Learn;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::io::Read;

#[derive(Default)]
struct Group {
    tick: u64,
    values: Vec<f64>,
    nulls: u64,
    invalid: u64,
}

fn read(input: impl Read, tick_column: &str, column: &str) -> Result<Vec<Group>> {
    ensure!(
        !tick_column.is_empty() && !column.is_empty() && tick_column != column,
        "specify distinct tick and value columns"
    );
    let mut reader = crate::csv_input::reader(input.take(64 * 1024 * 1024 + 1));
    let headers = reader.headers()?;
    let index = |name: &str| -> Result<usize> {
        let mut matches = headers.iter().enumerate().filter(|(_, h)| *h == name);
        let (Some((i, _)), None) = (matches.next(), matches.next()) else {
            anyhow::bail!("expected exactly one column named {name:?}")
        };
        Ok(i)
    };
    let (time, value) = (index(tick_column)?, index(column)?);
    let mut groups = Vec::<Group>::new();
    let mut record = ::csv::StringRecord::new();
    let mut rows = 0;
    while reader.read_record(&mut record)? {
        rows += 1;
        ensure!(rows <= 1_000_000, "learning CSV exceeds one million rows");
        let raw = &record[time];
        ensure!(
            raw.bytes().all(|b| b.is_ascii_digit()),
            "invalid tick at row {rows}"
        );
        let tick: u64 = raw
            .parse()
            .with_context(|| format!("invalid tick at row {rows}"))?;
        if groups.last().is_none_or(|g| g.tick != tick) {
            ensure!(
                groups
                    .last()
                    .is_none_or(|g| g.tick.checked_add(1) == Some(tick)),
                "nonconsecutive tick at row {rows}"
            );
            ensure!(groups.len() < 2048, "learning CSV exceeds 2048 windows");
            groups.push(Group {
                tick,
                ..Group::default()
            });
        }
        let g = groups.last_mut().context("missing tick")?;
        let field = &record[value];
        if field.is_empty() {
            g.nulls += 1;
        } else if let Ok(x) = field.parse::<f64>()
            && x.is_finite()
        {
            g.values.push(x);
        } else {
            g.invalid += 1;
        }
    }
    ensure!(
        reader.get_ref().bytes <= 64 * 1024 * 1024,
        "learning CSV exceeds 64 MiB"
    );
    ensure!(groups.len() >= 48, "learning CSV needs at least 48 windows");
    Ok(groups)
}

fn cuts(training: &[Group]) -> Result<Vec<f64>> {
    let mut values: Vec<_> = training
        .iter()
        .flat_map(|g| g.values.iter().copied())
        .collect();
    ensure!(
        !values.is_empty(),
        "no finite values in first half of CSV windows"
    );
    values.sort_unstable_by(f64::total_cmp);
    let mut cuts = Vec::new();
    for q in [1].into_iter().chain((5..=95).step_by(5)).chain([99]) {
        let x = values[(q * values.len()).div_ceil(100) - 1];
        // Isolate tied prices, including a constant training series. A change
        // just above or below that value must land in a different bucket.
        if cuts.last() == Some(&x) && x.next_up().is_finite() {
            cuts.push(x.next_up());
        } else if cuts.last().is_none_or(|cut| *cut < x) {
            cuts.push(x);
        }
    }
    Ok(cuts)
}

pub fn learn_csv(
    input: impl Read,
    series: &str,
    tick_column: &str,
    column: &str,
    mut options: Value,
) -> Result<Value> {
    let request = options
        .as_object_mut()
        .context("learning options must be an object")?;
    for name in ["series", "history", "layout"] {
        ensure!(
            !request.contains_key(name),
            "cannot override {name} in CSV options"
        );
    }
    let groups = read(input, tick_column, column)?;
    let cuts = cuts(&groups[..groups.len() / 2])?;
    let history = groups
        .into_iter()
        .map(|g| {
            let mut bins = vec![0_u64; cuts.len() + 1];
            for value in g.values {
                bins[cuts.partition_point(|&cut| cut <= value)] += 1;
            }
            json!({"tick":g.tick, "bins":bins, "nulls":g.nulls, "invalid":g.invalid})
        })
        .collect();
    request.insert("series".into(), json!(series));
    request.insert("layout".into(), json!({"column":column,"cuts":cuts}));
    request.insert("history".into(), Value::Array(history));
    serde_json::from_value::<Learn>(options)?.run()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;

    #[test]
    fn later_prices_cannot_poison_the_layout() {
        let run = |later: u64| {
            let mut csv = String::from("day,price\n");
            for day in 110..158 {
                let price = if day < 134 { 7 } else { later };
                for _ in 0..100 {
                    writeln!(csv, "{day},{price}").unwrap();
                }
                writeln!(csv, "{day},\n{day},bad\n{day},NaN\n{day},inf").unwrap();
            }
            // Score volume alone so a deliberately poisoned second half cannot
            // cause a shape veto and hide the proposed layout from this test.
            learn_csv(
                csv.as_bytes(),
                "orders",
                "day",
                "price",
                json!({"signals":["volume"]}),
            )
            .unwrap()
        };
        let clean = run(7);
        let changed = run(100_000);
        assert_eq!(clean["status"], "shadow");
        assert_eq!(clean["through_tick"], 157);
        assert_eq!(clean["policy"], changed["policy"]);
        assert_eq!(clean["reference"], changed["reference"]);
        assert_eq!(
            clean["policy"]["layout"]["cuts"],
            json!([7.0, 7.0_f64.next_up()])
        );
        assert_eq!(
            clean["reference"]["slots"][0],
            json!({"bins":[0,2400,0],"nulls":24,"invalid":72})
        );
    }

    #[test]
    fn rejects_bad_columns_ticks_and_overrides() {
        for csv in [
            "day,day,price\n0,0,1\n",
            "day,price\n0,1\n2,1\n",
            "day,price\n1,1\n0,1\n",
            "day,price\n-1,1\n",
            "day,price\n18446744073709551615,1\n0,1\n",
            "day,price\n0,1,2\n",
        ] {
            let e = read(csv.as_bytes(), "day", "price").err().unwrap();
            assert!(!e.to_string().contains("at least 48 windows"));
        }
        for key in ["history", "layout", "series"] {
            let e = learn_csv(
                std::io::empty(),
                "orders",
                "day",
                "price",
                json!({(key):null}),
            )
            .unwrap_err();
            assert!(e.to_string().contains("cannot override"));
        }
    }
}
