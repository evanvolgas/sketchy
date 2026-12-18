# Did the replica and backup preserve the transfer?

Alice sends Bob 10 cents. The source now says 90 and 110. The replica and a restored copy both claim to have applied the transfer. They still show 100 and 100. All three balances sum to 200 and both copies agree with each other.

Compare **each copy to the source** at an independently chosen transaction boundary. A position tells you how far the system claims to have progressed. The contents tell you which effects survived.

## Try it offline

Run these blocks in one Bash or zsh session at the repository root with jq. All data is synthetic. The local CLI reads ordered JSON Lines. Only the receipts need to travel to the checker.

```sh
set -eu
set -o pipefail
sk=./target/release/sketchy
work=$(mktemp -d "${TMPDIR:-/tmp}/sketchy.XXXXXXXX")

# The job owner chooses which facts must agree and how many source rows exist.
cat > "$work/expected.json" <<'JSON'
{"lineage":"shop","position":"commit-42","dataset":"balances",
 "keys":["account"],"fields":["cents"],"source_rows":2}
JSON

# These headers simulate a collector. In production read each actual position.
for copy in source replica restore; do
  jq -c --arg id "$copy-42" '
    . + {id:$id,rows:.source_rows,complete:true} | del(.source_rows)
  ' "$work/expected.json" > "$work/$copy.jsonl"
done
printf '%s\n' '["alice","90"]' '["bob","110"]' >> "$work/source.jsonl"
for copy in replica restore; do
  printf '%s\n' '["alice","100"]' '["bob","100"]' >> "$work/$copy.jsonl"
done
```

Hash each export once. Keep the receipts private. They contain metadata and digests. A short list of possible balances may be guessable even from its digest.

```sh
for copy in source replica restore; do
  "$sk" snapshot < "$work/$copy.jsonl" > "$work/$copy.json"
done
jq -n --slurpfile expected "$work/expected.json" --slurpfile source "$work/source.json" \
  --slurpfile replica "$work/replica.json" --slurpfile restore "$work/restore.json" '
  {expected:$expected[0],source:$source[0],replica:$replica[0],restore:$restore[0]}
' > "$work/check.json"
"$sk" call check_snapshots < "$work/check.json" | jq '{verdict,holds,violations}'
```

Expect a rejection naming both copies. The same request works over HTTP or MCP. The self-contained `sketchy gate snapshots < "$work/check.json"` exits nonzero here. Stop on any error or nonzero exit. The command cannot publish or restore data.

## Keep the required columns under publisher control

Suppose a new consumer needs `region`. An old export can still match every balance while silently omitting the new field. Install a separate expectation file in the trusted publishing job. The job owner controls the executable, command, file path and contents. The producer supplies only the three receipts.

```sh
jq 'del(.expected)' "$work/check.json" > "$work/copies.json"
jq '.fields += ["region"]' "$work/expected.json" > "$work/required.json"
if "$sk" gate snapshots "$work/required.json" < "$work/copies.json" > "$work/result.json"; then
  echo "Unexpected pass" >&2
  exit 1
fi
jq -e 'select(.verdict == "hold") | {verdict,holds}' "$work/result.json"
```

Expect a hold. All three receipts omit a required field. Even the apparent balance mismatch needs comparable evidence under the new contract. Collect all three projections again with `region`.

In a real pipeline, continue only on exit zero. The two-input command refuses an inline `expected`, even if it agrees with the file. Protect the expectation file against edits by the producer. A caller who can change both sides can still manufacture agreement. The single-input CLI, HTTP and MCP forms evaluate whatever contract the caller supplies.

## Find the discrepancy locally

Keep the original exports on a trusted machine. The diagnostic joins rows by key and checks both files through the end. Compare its two receipt digests to the receipts used in your decision.

```sh
"$sk" snapshot diff "$work/source.jsonl" "$work/replica.jsonl" |
  jq '{missing_keys,extra_keys,changed_rows,changed_fields,first_difference}'
```

Both accounts exist in both files. Expect two changed rows, both in `cents`. The first difference is on line 2 of each file. For a missing or extra key, the side without a row has a null line number. Counts by field cover only shared keys. The report omits key values and cell contents. Field names and line numbers may still be sensitive.

The local diff exits zero when the comparison completes, including when it finds differences. Use `gate snapshots` for a decision.

## What if all three are wrong?

Suppose the payment ledger proves the transfer happened but the source still says 100 and 100. Here we simulate that fault. The three exports agree. The first call passes. For the second call, a job owner has independently calculated the digest for 90 and 110 from the payment ledger.

```sh
sed 's/"90"/"100"/;s/"110"/"100"/' "$work/source.jsonl" |
  "$sk" snapshot > "$work/stale.json"
jq --slurpfile stale "$work/stale.json" '.source=$stale[0]' "$work/check.json" > "$work/shared.json"
"$sk" gate snapshots < "$work/shared.json" | jq '{verdict,source_digest_checked}'

# This fixed test vector is specific to the two accounts and column names above.
pin=4d5315e564ba84b0ccadf374b70a3a5f425cdb36abe688339d969ef6ab250022
jq --arg pin "$pin" '.expected.source_content_digest=$pin' "$work/shared.json" |
  "$sk" call check_snapshots | jq '{verdict,matched,violations,source_digest_checked}'
```

The second call rejects the source. Both copies still appear under `matched` because they faithfully copied the wrong balances. In production, protect the expected configuration separately and require `source_digest_checked: true` if the independent check is mandatory. Copying the source's own digest into this field defeats the check.

## Interpret the decision

| Evidence | Decision |
|---|---|
| Both copies match the expected source | Pass |
| The restore is missing or reports a different position | Hold |
| All three agree but the source differs from the independent digest | Reject |
| A comparable replica differs and the restore is unavailable | Reject |
| Source row count disagrees with the independent expectation | Hold |
| An export is truncated, unsorted or has duplicate keys | Collection fails |

A confirmed violation wins over missing evidence. Check both `violations` and `holds`. A missing receipt produces a hold if there is no confirmed violation. A malformed request, including a missing required field in `expected`, fails before there is any decision. Never reuse the last result on error.

## What the check covers

- One export describes one complete projection of one dataset. Give each artifact a distinct ID. Obtain lineage, position and finality from the trusted collector. Names and positions are exact strings. A matching label cannot prove the right transaction was captured.
- Supply one compact JSON object on the first line. Follow it with one JSON array per row, key columns first, then fields. Use strings for keys and strings or JSON null for values. Preserve null separately from the empty string. Pick one canonical representation for each type on every system.
- Sort strictly by the tuple of decoded key strings in UTF-8 byte order. In this order "10" precedes "2". Source and copies may have different physical row order. The collector must sort each export before hashing.
- Protect the expected contract, collection jobs and receipts independently. A checksum cannot authenticate its source. A fabricated or shared faulty input can still pass. A field left out of all three exports is invisible.
- This compares observed state only. It cannot establish continuous replication, intermediate transaction atomicity or recovery time. Run a real restore, check its boundary independently and sample multiple points in time.

## Try a price shift that no histogram can catch

Continue in the same shell with SQLite 3 and its JSON functions. In the bundled [retail sample](../OnlineRetail.csv), 999 lines have just 944 distinct invoice and stock-code pairs. Using those pairs as keys would make 42 groups ambiguous. Here we assign synthetic line IDs **before** changing any prices. In a pipeline, preserve the source's durable line ID across systems. Independently numbering rows after an export can produce false differences or hide real ones.

```sh
sqlite3 -bail :memory: <<'SQL' > "$work/lines.jsonl"
CREATE TABLE lines(invoice TEXT, stock TEXT, description TEXT, quantity TEXT,
  ordered TEXT, UnitPrice TEXT, customer TEXT, country TEXT);
.import --csv --skip 1 OnlineRetail.csv lines
SELECT json_object('id','original','lineage','shop','position','close',
  'dataset','lines','keys',json_array('line_id'),'fields',json_array('price'),
  'rows',count(*),'complete',json('true')) FROM lines;
SELECT json_array(printf('%04d',rowid),UnitPrice) FROM lines ORDER BY rowid;
SQL

# Move each price back one line, wrapping the first price to the end.
jq -cs '
  (.[0] + {id:"shifted"}), (.[1:] as $rows |
    range(0; $rows|length) as $i |
    [$rows[$i][0],$rows[($i+1) % ($rows|length)][1]])
' "$work/lines.jsonl" > "$work/shifted.jsonl"
"$sk" snapshot diff "$work/lines.jsonl" "$work/shifted.jsonl" |
  jq '{missing_keys,extra_keys,changed_rows,changed_fields}'
```

Every key remains present and the price histogram is identical. Expect **740 changed rows**. Adjacent equal prices explain why some assignments stay correct. This small example loads the file into jq. Sketchy itself streams both ordered files.

## Wire format for collectors

The first line requires all eight fields shown above, including `complete: true` and `rows` equal to the actual number of arrays. Provide 1–32 key names and 1–256 field names, unique across both lists. Labels must be 1–256 UTF-8 bytes with no control characters or surrounding whitespace. The row limit is 9,007,199,254,740,991. Each line including its terminator must fit in 1 MiB. A final newline is optional. Hashing makes one pass over sorted rows. Sorting and taking a consistent export are the caller’s responsibility.

`snapshot` returns the header under `snapshot`, a `content_digest` and a `receipt_digest`. Send the entire receipt unchanged. The receipt checksum binds the metadata to the content to detect accidental edits. Anyone able to replace the export can recalculate that checksum. The gate's `check_id` identifies the comparison including the expected configuration and the three receipt slots.

To reproduce the **content digest** in another language, feed SHA-256 the following bytes in order. Use unsigned 64-bit big-endian integers for every count and length.

1. ASCII `snapshot-content-v1` and one zero byte.
2. Key count, then each key name. Field count, then each field name. Encode each string as its UTF-8 **byte** length followed by those bytes.
3. Row count, then each cell in row order, including keys. Encode strings as above. Encode JSON null as eight bytes of `ff` with no payload.

Use 64 lowercase hexadecimal digits. JSON whitespace and escape choices disappear during decoding. Decimal scale, time zones and Unicode normalization remain your responsibility. The digest excludes the artifact ID and position so that separate captures can agree. The gate checks those labels separately.
