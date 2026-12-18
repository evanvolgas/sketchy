//! Single-thread hot-input microbenchmark of three public library functions.
use sketchy::{Counts, Layout, compare};
use std::fmt::Write;
use std::hint::black_box;
use std::time::Instant;

const RANGE: usize = 1 << 20;

// Independent integer division oracle for power-of-two layouts.
fn fixture(rows: usize, bins: usize) -> (String, Counts) {
    let mut csv = String::from("price,id\n");
    let mut expected = Counts {
        bins: vec![0; bins],
        invalid: 0,
        nulls: 0,
    };
    let mut state = 1_u64;
    for i in 0..rows {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let value = (state >> 44) as usize;
        match i % 100 {
            0 => {
                writeln!(csv, ",{i}").unwrap();
                expected.nulls += 1;
            }
            1 => {
                writeln!(csv, "bad,{i}").unwrap();
                expected.invalid += 1;
            }
            _ => {
                writeln!(csv, "{value},{i}").unwrap();
                expected.bins[value / (RANGE / bins)] += 1;
            }
        }
    }
    (csv, expected)
}

// Double the batch until a warmup lasts at least 20 ms, then fix its size.
fn measure<T>(op: &str, bins: usize, rows: usize, mut f: impl FnMut() -> T) {
    let mut run = |batch| {
        let start = Instant::now();
        for _ in 0..batch {
            black_box(f());
        }
        start.elapsed().as_secs_f64()
    };
    let mut batch = 1;
    while run(batch) < 0.020 {
        batch *= 2;
    }
    let mut ns = [0.; 7];
    for sample in &mut ns {
        *sample = run(batch) * 1e9 / f64::from(batch);
    }
    ns.sort_by(f64::total_cmp);
    let units = if op == "profile" { rows } else { 1 };
    println!(
        "{op},{bins},{rows},{batch},{:.1},{:.1},{:.1},{:.0}",
        ns[0],
        ns[3],
        ns[6],
        units as f64 * 1e9 / ns[3]
    );
}

fn main() {
    println!("op,bins,rows_per_input,batch,min_ns,median_ns,max_ns,median_units_per_sec");
    for bins in [8, 32, 128, 1024] {
        let layout = Layout {
            column: "price".to_string(),
            cuts: (1..bins).map(|i| (i * RANGE / bins) as f64).collect(),
            levels: vec![],
        };
        for rows in [10_000, 100_000, 1_000_000] {
            let (csv, a) = fixture(rows, bins);
            let input = csv.as_bytes();
            assert_eq!(layout.profile(input).unwrap(), a);
            measure("profile", bins, rows, || {
                black_box(&layout).profile(black_box(input)).unwrap()
            });
            // Move a fifth of each lower bin to its upper counterpart, rounding down.
            let mut b = a.clone();
            for i in 0..bins / 2 {
                let moved = a.bins[i] / 5;
                b.bins[i] -= moved;
                b.bins[i + bins / 2] += moved;
            }
            let merged = a.merge(&b, &layout).unwrap();
            assert_eq!(merged.nulls, 2 * a.nulls);
            assert_eq!(merged.invalid, 2 * a.invalid);
            for i in 0..bins {
                assert_eq!(merged.bins[i], a.bins[i] + b.bins[i]);
            }
            let gap = compare(&layout, &a, 1, &b).unwrap().shape.unwrap();
            let delta: u64 = (0..bins / 2).map(|i| a.bins[i] / 5).sum();
            assert!((gap - delta as f64 / a.bins.iter().sum::<u64>() as f64).abs() < 1e-12);
            measure("merge", bins, rows, || {
                black_box(&a)
                    .merge(black_box(&b), black_box(&layout))
                    .unwrap()
            });
            measure("compare", bins, rows, || {
                compare(black_box(&layout), black_box(&a), 1, black_box(&b)).unwrap()
            });
        }
    }
}
