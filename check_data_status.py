#!/usr/bin/env python3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BCI = ROOT / 'data' / 'raw' / 'bci_comp_iv_2a'
PHY = ROOT / 'data' / 'raw' / 'physionet_eegmmidb'

bci_expected = [BCI / f'A{s:02d}{split}.mat' for s in range(1, 10) for split in ('T', 'E')]
bci_present = [p for p in bci_expected if p.exists() and p.stat().st_size > 1024 * 1024]
print(f'BCI2a MAT files: {len(bci_present)}/{len(bci_expected)}')
print(f'BCI2a size: {sum(p.stat().st_size for p in bci_present)/1024/1024:.1f} MiB')

records_file = PHY / 'RECORDS'
if records_file.exists():
    records = [line.strip() for line in records_file.read_text().splitlines() if line.strip()]
    present = [PHY / r for r in records if (PHY / r).exists() and (PHY / r).stat().st_size > 0]
    print(f'PhysioNet EDF records: {len(present)}/{len(records)}')
    print(f'PhysioNet EDF size: {sum(p.stat().st_size for p in present)/1024/1024:.1f} MiB')
else:
    print('PhysioNet RECORDS file: missing')
