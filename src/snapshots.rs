//! Compare independent exports at one declared transaction boundary. The
//! collector streams ordered rows locally. Only receipts travel to the gate.
//! Neither digest authenticates a collector or establishes the observed cut.
use crate::wap::{digest, hex};
use anyhow::{Result, bail, ensure};
use schemars::JsonSchema;
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{DeserializeOwned, Error},
};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    io::{BufRead, Read},
};

const MAX_LINE: u64 = 1 << 20;
const MAX_ROWS: u64 = (1 << 53) - 1;

#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Header {
    id: String,
    lineage: String,
    position: String,
    dataset: String,
    keys: Vec<String>,
    fields: Vec<String>,
    rows: u64,
    complete: bool,
}

#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    #[serde(deserialize_with = "object")]
    snapshot: Header,
    content_digest: String,
    receipt_digest: String,
}

#[derive(Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Expected {
    lineage: String,
    position: String,
    dataset: String,
    keys: Vec<String>,
    fields: Vec<String>,
    source_rows: u64,
    /// Optionally pin the projected state from an independently maintained ledger.
    #[serde(
        default,
        deserialize_with = "required_digest",
        skip_serializing_if = "Option::is_none"
    )]
    #[schemars(with = "String")]
    source_content_digest: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CheckSnapshots {
    /// The independently chosen cut, projection and closed source row count.
    #[serde(deserialize_with = "object")]
    expected: Expected,
    /// Trusted receipt of the reference export from the local snapshot command.
    #[serde(default, deserialize_with = "receipt")]
    source: Option<Receipt>,
    #[serde(default, deserialize_with = "receipt")]
    replica: Option<Receipt>,
    #[serde(default, deserialize_with = "receipt")]
    restore: Option<Receipt>,
}

// Serde also accepts positional arrays for structs. Metadata needs named
// fields so a field swap cannot silently change the meaning of a check.
fn object<'de, D: Deserializer<'de>, T: DeserializeOwned>(d: D) -> Result<T, D::Error> {
    let map = Map::deserialize(d)?;
    T::deserialize(Value::Object(map)).map_err(D::Error::custom)
}

fn receipt<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Receipt>, D::Error> {
    Option::<Map<String, Value>>::deserialize(d)?
        .map(|m| Receipt::deserialize(Value::Object(m)))
        .transpose()
        .map_err(D::Error::custom)
}

fn valid_digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

// A present but malformed pin, even null, must never disable verification.
fn required_digest<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    let value = String::deserialize(d)?;
    if !valid_digest(&value) {
        return Err(D::Error::custom("invalid expected source digest"));
    }
    Ok(Some(value))
}

fn label(s: &str) -> bool {
    (1..=256).contains(&s.len()) && s.trim() == s && !s.contains(char::is_control)
}

fn projection(keys: &[String], fields: &[String]) -> bool {
    let mut names = BTreeSet::new();
    (1..=32).contains(&keys.len())
        && (1..=256).contains(&fields.len())
        && keys
            .iter()
            .chain(fields)
            .all(|s| label(s) && names.insert(s))
}

impl Header {
    fn validate(&self) -> Result<()> {
        ensure!(self.complete, "snapshot is not complete");
        ensure!(
            [&self.id, &self.lineage, &self.position, &self.dataset]
                .into_iter()
                .all(|s| label(s))
                && self.rows <= MAX_ROWS
                && projection(&self.keys, &self.fields),
            "invalid snapshot metadata"
        );
        Ok(())
    }

    fn seal(&self, content: &str) -> Result<String> {
        digest(("snapshot-receipt-v1", self, content))
    }
}

fn line(input: &mut impl BufRead, buf: &mut Vec<u8>) -> Result<bool> {
    buf.clear();
    let n = input.take(MAX_LINE + 1).read_until(b'\n', buf)?;
    ensure!((n as u64) <= MAX_LINE, "snapshot line exceeds 1 MiB");
    Ok(n > 0)
}

fn cell(hash: &mut Sha256, s: Option<&str>) {
    match s {
        None => hash.update(u64::MAX.to_be_bytes()),
        Some(s) => {
            hash.update((s.len() as u64).to_be_bytes());
            hash.update(s.as_bytes());
        }
    }
}

struct Export<R> {
    input: R,
    header: Header,
    buffer: Vec<u8>,
    row: Vec<Option<String>>,
    seen: u64,
    hash: Sha256,
}

impl<R: BufRead> Export<R> {
    fn open(mut input: R) -> Result<Self> {
        let mut buffer = Vec::new();
        ensure!(line(&mut input, &mut buffer)?, "missing snapshot header");
        ensure!(
            buffer.iter().find(|c| !c.is_ascii_whitespace()) == Some(&b'{'),
            "expected snapshot header object"
        );
        let header: Header = serde_json::from_slice(&buffer)
            .map_err(|_| anyhow::anyhow!("invalid snapshot header"))?;
        header.validate()?;
        let mut hash = Sha256::new().chain_update(b"snapshot-content-v1\0");
        for columns in [&header.keys, &header.fields] {
            hash.update((columns.len() as u64).to_be_bytes());
            for name in columns {
                cell(&mut hash, Some(name));
            }
        }
        hash.update(header.rows.to_be_bytes());
        Ok(Self {
            input,
            header,
            buffer,
            row: Vec::new(),
            seen: 0,
            hash,
        })
    }

    fn advance(&mut self) -> Result<()> {
        if self.seen == self.header.rows {
            self.row.clear();
            return Ok(());
        }
        let i = self.seen + 1;
        let k = self.header.keys.len();
        ensure!(
            line(&mut self.input, &mut self.buffer)?,
            "missing snapshot row {i}"
        );
        let row: Vec<Option<String>> = serde_json::from_slice(&self.buffer)
            .map_err(|_| anyhow::anyhow!("expected strings or null at snapshot row {i}"))?;
        ensure!(
            row.len() == k + self.header.fields.len(),
            "wrong width at snapshot row {i}"
        );
        ensure!(
            row[..k].iter().all(Option::is_some),
            "null key at snapshot row {i}"
        );
        ensure!(
            self.row.is_empty() || row[..k] > self.row[..k],
            "duplicate or unordered key at snapshot row {i}"
        );
        for value in &row {
            cell(&mut self.hash, value.as_deref());
        }
        self.row = row;
        self.seen = i;
        Ok(())
    }

    fn finish(mut self) -> Result<Receipt> {
        ensure!(self.seen == self.header.rows, "snapshot not fully read");
        ensure!(
            !line(&mut self.input, &mut self.buffer)?,
            "more rows than declared"
        );
        let content_digest = hex(&self.hash.finalize())?;
        let receipt_digest = self.header.seal(&content_digest)?;
        Ok(Receipt {
            snapshot: self.header,
            content_digest,
            receipt_digest,
        })
    }
}

/// Stream a sorted projection. A truncated or malformed export cannot yield a receipt.
pub fn collect(input: impl BufRead) -> Result<Receipt> {
    let mut export = Export::open(input)?;
    while export.seen < export.header.rows {
        export.advance()?;
    }
    export.finish()
}

/// Merge two sorted exports locally. Return file positions and field counts
/// without revealing the key or any payload. Always validate both tails.
pub fn diff(source: impl BufRead, copy: impl BufRead) -> Result<Value> {
    use anyhow::Context;
    use std::{
        cmp::Ordering::{Equal, Greater, Less},
        collections::BTreeMap,
    };
    let mut a = Export::open(source).context("source")?;
    let mut b = Export::open(copy).context("copy")?;
    let (x, y) = (&a.header, &b.header);
    ensure!(x.id != y.id, "expected distinct artifact IDs");
    ensure!(
        x.lineage == y.lineage && x.position == y.position,
        "lineage or position differs"
    );
    ensure!(
        x.dataset == y.dataset && x.keys == y.keys && x.fields == y.fields,
        "dataset or projection differs"
    );
    let k = x.keys.len();
    let (mut missing, mut extra, mut changed) = (0u64, 0u64, 0u64);
    let mut counts = vec![0u64; x.fields.len()];
    let mut first = None;
    a.advance().context("source")?;
    b.advance().context("copy")?;
    while !a.row.is_empty() || !b.row.is_empty() {
        let order = if a.row.is_empty() {
            Greater
        } else if b.row.is_empty() {
            Less
        } else {
            a.row[..k].cmp(&b.row[..k])
        };
        match order {
            Less => missing += 1,
            Greater => extra += 1,
            Equal if a.row[k..] != b.row[k..] => {
                changed += 1;
                for (i, n) in counts.iter_mut().enumerate() {
                    if a.row[k + i] != b.row[k + i] {
                        *n += 1;
                    }
                }
            }
            Equal => {}
        }
        if first.is_none() && missing + extra + changed > 0 {
            first = Some(json!({"source_line":(order!=Greater).then_some(a.seen+1),
                              "copy_line":(order!=Less).then_some(b.seen+1)}));
        }
        if order != Greater {
            a.advance().context("source")?;
        }
        if order != Less {
            b.advance().context("copy")?;
        }
    }
    let a = a.finish().context("source")?;
    let b = b.finish().context("copy")?;
    let fields: BTreeMap<_, _> = a
        .snapshot
        .fields
        .iter()
        .zip(counts)
        .filter(|(_, n)| *n > 0)
        .collect();
    Ok(
        json!({"missing_keys":missing,"extra_keys":extra,"changed_rows":changed,
              "changed_fields":fields,"first_difference":first,
              "source_receipt_digest":a.receipt_digest,"copy_receipt_digest":b.receipt_digest}),
    )
}

impl Expected {
    fn compare<'a>(
        &self,
        name: &str,
        input: &'a Option<Receipt>,
        holds: &mut Vec<String>,
    ) -> Result<Option<&'a Receipt>> {
        let Some(r) = input else {
            holds.push(format!("{name} receipt missing"));
            return Ok(None);
        };
        let h = &r.snapshot;
        if h.validate().is_err()
            || !valid_digest(&r.content_digest)
            || h.seal(&r.content_digest)? != r.receipt_digest
        {
            holds.push(format!("{name} receipt invalid"));
        } else if h.lineage != self.lineage || h.position != self.position {
            holds.push(format!("{name} lineage or position differs"));
        } else if h.dataset != self.dataset || h.keys != self.keys || h.fields != self.fields {
            holds.push(format!("{name} dataset or projection differs"));
        } else if name == "source" && h.rows != self.source_rows {
            holds.push("source row count differs from expectation".into());
        } else {
            return Ok(Some(r));
        }
        Ok(None)
    }
}

impl CheckSnapshots {
    pub fn run(&self) -> Result<Value> {
        let e = &self.expected;
        if !(label(&e.lineage)
            && label(&e.position)
            && label(&e.dataset)
            && projection(&e.keys, &e.fields)
            && e.source_rows <= MAX_ROWS)
        {
            bail!("invalid expected snapshot contract");
        }
        let mut holds = Vec::new();
        let mut violations = Vec::new();
        let mut matched = Vec::new();
        let source = e.compare("source", &self.source, &mut holds)?;
        let replica = e.compare("replica", &self.replica, &mut holds)?;
        let restore = e.compare("restore", &self.restore, &mut holds)?;
        if let (Some(a), Some(b)) = (replica, restore)
            && a.snapshot.id == b.snapshot.id
        {
            holds.push("replica and restore reuse an artifact ID".into());
        }
        let mut source_digest_checked = false;
        if let Some(s) = source {
            if let Some(pin) = &e.source_content_digest {
                source_digest_checked = true;
                if pin != &s.content_digest {
                    violations.push("source content differs from expected digest".into());
                }
            }
            for (name, r) in [("replica", replica), ("restore", restore)] {
                let Some(r) = r else { continue };
                if r.snapshot.id == s.snapshot.id {
                    holds.push(format!("{name} reuses the source artifact ID"));
                } else if r.snapshot.rows != s.snapshot.rows {
                    violations.push(format!(
                        "{name} has {} rows, source has {}",
                        r.snapshot.rows, s.snapshot.rows
                    ));
                } else if r.content_digest != s.content_digest {
                    violations.push(format!("{name} content differs from source"));
                } else {
                    matched.push(name);
                }
            }
        }
        let verdict = if !violations.is_empty() {
            "reject"
        } else if !holds.is_empty() {
            "hold"
        } else {
            "pass"
        };
        let check_id = digest((
            "check-snapshots-v1",
            e,
            &self.source,
            &self.replica,
            &self.restore,
            verdict,
        ))?;
        Ok(
            json!({"verdict":verdict,"holds":holds,"violations":violations,"matched":matched,
            "source_digest_checked":source_digest_checked, "check_id":check_id,"scope":"Supplied exports only. Verify collector identity, transaction position and source coverage independently."}),
        )
    }
}
