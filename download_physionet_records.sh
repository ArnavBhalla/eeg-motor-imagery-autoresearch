#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHY_DIR="$ROOT/data/raw/physionet_eegmmidb"
BASE="https://physionet.org/files/eegmmidb/1.0.0"
mkdir -p "$PHY_DIR"

if [ ! -f "$PHY_DIR/RECORDS" ]; then
  curl -L --fail --retry 5 --retry-delay 2 -o "$PHY_DIR/RECORDS" "$BASE/RECORDS"
fi
if [ ! -f "$PHY_DIR/SHA256SUMS.txt" ]; then
  curl -L --fail --retry 5 --retry-delay 2 -o "$PHY_DIR/SHA256SUMS.txt" "$BASE/SHA256SUMS.txt"
fi

python3 - <<'PY' > "$PHY_DIR/download_manifest.tsv"
from pathlib import Path
root = Path('data/raw/physionet_eegmmidb')
base = 'https://physionet.org/files/eegmmidb/1.0.0'
for rel in (root / 'RECORDS').read_text().splitlines():
    rel = rel.strip()
    if not rel or rel.startswith('#'):
        continue
    local = root / rel
    print(f'{base}/{rel}\t{local}')
PY

cat "$PHY_DIR/download_manifest.tsv" | xargs -P 8 -n 2 sh -c '
  url="$0"; out="$1"; mkdir -p "$(dirname "$out")";
  if [ -s "$out" ]; then exit 0; fi
  curl -L --fail --continue-at - --retry 5 --retry-delay 2 -o "$out" "$url"
'
