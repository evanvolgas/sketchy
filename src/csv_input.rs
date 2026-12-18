//! The csv decoder is intentionally permissive about quotes. Check the wire
//! syntax while streaming so a malformed *unselected* field cannot absorb
//! later records. Leave UTF-8, field decoding and record widths to csv.
use std::io::{self, Read};

#[derive(Clone, Copy)]
enum Field {
    Start,
    Plain,
    Quoted,
    AfterQuote,
}

pub(crate) struct Checked<R> {
    input: R,
    field: Field,
    pub(crate) bytes: u64,
}

pub(crate) fn reader<R: Read>(input: R) -> csv::Reader<Checked<R>> {
    csv::Reader::from_reader(Checked {
        input,
        field: Field::Start,
        bytes: 0,
    })
}

impl<R: Read> Read for Checked<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        use Field::*;
        if buf.is_empty() {
            return Ok(0);
        }
        let mut n = self.input.read(buf)?;
        // csv-core recognizes the leading UTF-8 BOM only in the first
        // buffer. Include the byte after the marker too, since an
        // empty buffer after stripping it would be mistaken for EOF.
        if self.bytes == 0 && n != 0 && buf[0] == 0xef {
            while n < 4.min(buf.len()) {
                match self.input.read(&mut buf[n..]) {
                    Ok(0) => break,
                    Ok(k) => n += k,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            }
        }
        if n == 0 && matches!(self.field, Quoted) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unterminated quoted CSV field at EOF after {} bytes",
                    self.bytes
                ),
            ));
        }
        let start = if self.bytes == 0 && buf[..n].starts_with(b"\xef\xbb\xbf") {
            3
        } else {
            0
        };
        for (i, &byte) in buf[..n].iter().enumerate().skip(start) {
            self.field = match (self.field, byte) {
                (Quoted, b'"') => AfterQuote,
                (Quoted, _) => Quoted,
                (_, b',' | b'\n' | b'\r') => Start,
                (Start | AfterQuote, b'"') => Quoted,
                (Plain, b'"') | (AfterQuote, _) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid CSV quoting at byte {}", self.bytes + i as u64 + 1),
                    ));
                }
                (Start | Plain, _) => Plain,
            };
        }
        self.bytes += n as u64;
        Ok(n)
    }
}
