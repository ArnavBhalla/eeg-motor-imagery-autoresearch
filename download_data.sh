#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BCI_DIR="$ROOT/data/raw/bci_comp_iv_2a"
PHY_DIR="$ROOT/data/raw/physionet_eegmmidb"
mkdir -p "$BCI_DIR" "$PHY_DIR"

printf '\n== Downloading BCI Competition IV Dataset 2a / BNCI 001-2014 MAT files ==\n'
BASE="http://bnci-horizon-2020.eu/database/data-sets/001-2014"
for n in $(seq 1 9); do
  s=$(printf "%02d" "$n")
  for split in T E; do
    file="A${s}${split}.mat"
    url="$BASE/$file"
    echo "Fetching $file"
    curl -L --fail --continue-at - --retry 5 --retry-delay 2 -o "$BCI_DIR/$file" "$url"
  done
done

printf '\n== Downloading PhysioNet EEG Motor Movement/Imagery Database ==\n'
printf 'This is large. Using wget mirror mode with resume support.\n'
wget -c -r -np -nH --cut-dirs=3 -R "index.html*" \
  -P "$PHY_DIR" \
  https://physionet.org/files/eegmmidb/1.0.0/

printf '\nDownloads complete.\n'
