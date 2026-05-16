# EEG Motor Imagery AutoResearch

Karpathy-style AutoResearch scaffold for EEG motor imagery classification.

## Goal

Autonomously improve a 4-class motor-imagery EEG classifier under a frozen evaluation protocol.

## Datasets

Data is stored under `data/raw/`:

- `data/raw/bci_comp_iv_2a/` — BCI Competition IV Dataset 2a / BNCI Horizon 2020 dataset 001-2014, 9 subjects, 4 classes, 22 EEG channels.
- `data/raw/physionet_eegmmidb/` — PhysioNet EEG Motor Movement/Imagery Database, 109 subjects.

## AutoResearch contract

- Human-authored policy: `program.md`
- Immutable setup/evaluation files: `prepare.py`, `evaluate.py`, `run_experiment.py`, `splits/`, `data/`
- Editable experimental surface: `model.py`
- Experiment log: `results.tsv`

Do not run autonomous experiments until a human explicitly starts the loop.

## Suggested first command later, when ready

```bash
uv run python run_experiment.py --dataset bci2a --subject 1 --budget-minutes 10
```

The setup is intentionally conservative: the benchmark/evaluator should be treated as frozen and only `model.py` should be edited by the AutoResearch agent.
