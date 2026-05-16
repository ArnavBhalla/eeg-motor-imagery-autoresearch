# Data sources

## BCI Competition IV Dataset 2a / BNCI Horizon 2020 dataset 001-2014

Canonical public mirror used here:

- <http://bnci-horizon-2020.eu/database/data-sets/001-2014/>

Expected files:

- `A01T.mat` ... `A09T.mat`
- `A01E.mat` ... `A09E.mat`

This is the standard 9-subject, 4-class motor imagery benchmark derived from BCI Competition IV Dataset 2a.

## PhysioNet EEG Motor Movement/Imagery Database

Canonical source:

- <https://physionet.org/content/eegmmidb/1.0.0/>
- File endpoint: <https://physionet.org/files/eegmmidb/1.0.0/>

The full dataset has 109 subjects, with EDF recordings and annotation/event files. It is large; keep it under `data/raw/physionet_eegmmidb/` and do not commit it.

## Notes

- Raw data is immutable for AutoResearch purposes.
- Splits and evaluation rules are frozen and must not be edited by the agent.
- Check dataset licenses/citation requirements before publication.
