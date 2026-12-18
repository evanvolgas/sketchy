# Offline installation review

Tested a snapshot of the Rust rewrite on December 17, 2026, with Cargo and Rust 1.100.1 on Apple Silicon. The local test used a fresh working directory, a private installation prefix, a copy of the registry cache and Cargo offline mode. No registry lookup, publication, global installation or cloud connection was involved.

## Install a known copy

From a trusted checkout with its locked dependencies already cached, use a fresh destination.

```sh
prefix=$(mktemp -d)
cargo install --path . --locked --offline --root "$prefix"
"$prefix/bin/sketchy" --version
"$prefix/bin/sketchy" demo --json
```

Use the absolute executable path for MCP. The binary contains the demo inputs, including the reduced dbt artifacts and a synthetic order contract. The database rehearsal scripts, connectors, research and guides require the checkout. For a quick demo, the [README](../README.md) shows how to run the release executable directly without installing it.

The [manifest](../Cargo.toml) sets `publish = false`. The project has no demonstrated claim to a registry name in this offline test. An unqualified `cargo install sketchy` requests a package from a registry. A bare `sketchy` can also run an older executable on the user's PATH. Use the path above or the executable you just built.

A fresh Cargo home with no dependency cache failed offline while resolving `anyhow`. A lockfile fixes dependency versions but contains no dependency sources. The default feature set needs a C build toolchain, including for bundled SQLite. On this host the locked graph included `rusqlite` 0.44.0 and `uuid` 1.29.3, both declaring Rust 1.89.0. This is a lower bound for that graph. Only 1.100.1 was tested.

## What the source archive contains

I used a Git-free copy and added empty marker files resembling local data. All sizes are from this snapshot and include the test markers where applicable. Cargo treats the Snowflake bridge as a separate package.

| Snapshot | Files | Compressed archive | Observations |
|---|---:|---:|---|
| Original manifest | 161 | 425.1 KiB | Included `private-draft.json` in the project root, `src/unrelated.txt`, study outputs and the dbt demo profile. Omitted hidden markers under `.local` and `.env`. |
| Explicit package allowlist | 62 | 127.8 KiB | Kept code, tests, lockfile, README, logo and named example inputs. Excluded every marker and research result. |

The dbt demo profile uses environment variables. Its inclusion did not demonstrate a credential leak. The test shows how a future nonhidden file could enter an archive unexpectedly. The installation prefix itself only needs the binary and Cargo's installation metadata.

Review this list after adding a fixture or a new integration.

```sh
cargo package --locked --offline --list
cargo package --locked --offline
```

## Verification

Cargo built the allowlisted archive from its own extracted source. Its lockfile was byte-identical to the checkout's. I installed the checkout, the original archive and the smaller archive into separate prefixes, reusing an isolated Cargo build cache. All three launched from an unrelated working directory. The checkout and smaller archive returned identical demo JSON, listed 18 tools, passed the single-table example and exited nonzero for the release containing orphan payments. The packaged test runs each reported 96 passed, zero failed and five ignored database tests. No live database or dbt job ran as part of this review.

Keep the package private until its distribution name, rights and source location have been settled. If distributing the source archive on its own, provide a standalone guide or point readers to a versioned checkout. The root README assumes the full project tree and links to study and integration files that are intentionally absent from the smaller archive.
