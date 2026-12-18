#!/usr/bin/env bash
# One end-to-end pilot. No persistent source or third-party credentials.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
export SKETCHY_BIN=${SKETCHY_BIN:-"$root/target/release/sketchy"}
export SKETCHY_DBT_POSTCHECK="$root/integrations/pilot/review.sh"
export SKETCHY_DEMO_PRESSURE=1
export SKETCHY_DEMO_GUARD=1
out=${1:-$(mktemp -d)/builds}
echo "Local demo output in $out"
bash "$root/integrations/dbt/demo.sh" "$out"
bash "$root/integrations/pilot/observe.sh" "$out"
echo "Verified the valid, failed, omitted, empty, changed and masked builds."
