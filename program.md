# EEG Motor Imagery AutoResearch Program

You are running Karpathy-style AutoResearch on EEG motor imagery classification.

Your job is to improve `model.py`, the only editable research surface, while leaving the data preparation, splits, evaluation harness, and experiment runner unchanged.

## Objective

Improve 4-class motor imagery classification from EEG for the BCI Competition IV Dataset 2a / BNCI Horizon 2020 dataset 001-2014 benchmark.

Primary metric:

```text
val_kappa
```

Higher is better. Cohen's kappa is the primary metric because it accounts for chance-level 4-class classification.

Secondary metric:

```text
val_accuracy
```

Higher is better.

Report test metrics only for human review. Do not optimize directly against test metrics.

## Benchmark and data

Datasets are local under:

```text
data/raw/bci_comp_iv_2a/
data/raw/physionet_eegmmidb/
```

The main benchmark is BCI Competition IV Dataset 2a:

- 9 subjects
- 4 imagined movement classes: left hand, right hand, feet, tongue
- 22 EEG channels
- subject-specific train/eval protocol

PhysioNet EEG Motor Movement/Imagery is present as an additional reference/source dataset, but the first AutoResearch loop should optimize the BCI2a benchmark unless a human explicitly changes the benchmark.

## Immutable files and directories

You must never modify:

```text
prepare.py
evaluate.py
run_experiment.py
DATA_SOURCES.md
README.md
program.md
splits/
data/
```

You must not move, rename, delete, rewrite, resplit, or relabel raw data.

You must not modify evaluator code, leakage checks, split definitions, metric computation, or latency measurement.

## Editable file

You may modify only:

```text
model.py
```

`model.py` must expose the interface expected by `run_experiment.py`:

```python
build_model(n_channels: int, n_classes: int, sfreq: float, input_samples: int) -> torch.nn.Module
make_training_config() -> dict
preprocess_epochs(X_train, y_train, X_val, y_val, X_test, y_test, sfreq) -> tuple
```

If you need helper classes/functions, define them inside `model.py`.

## Search space

Promising research directions include:

- Frequency band selection: alpha 8-13 Hz, beta 13-30 Hz, broadband 4-40 Hz, learned temporal filters
- Spatial filtering: CSP-inspired layers, Laplacian-like channel mixing, learned spatial convolutions, covariance/Riemannian features
- Architectures: EEGNet, ShallowConvNet, DeepConvNet, EEG-Conformer-inspired compact attention, temporal convolutional networks, graph/channel attention
- Subject-specific vs cross-subject pretraining/fine-tuning, if supported by the immutable runner
- Augmentation: sliding windows, temporal cropping, Gaussian noise, amplitude scaling, frequency perturbation, channel dropout
- Training strategy: class-balanced loss, label smoothing, early stopping, optimizer/schedule, weight decay, batch size
- Latency-aware simplification: smaller models with similar kappa are valuable

## Guardrails

All guardrails are hard constraints:

1. **No leakage**
   - Test sessions, test subjects, and evaluation labels must never be used for training.
   - Do not infer labels from file names, ordering artifacts, or evaluation files.
   - Do not modify split construction.

2. **Latency**
   - Inference latency must be under 100 ms per trial/window on the local machine according to the immutable evaluator.

3. **Calibration budget**
   - Training must finish in under 10 minutes per subject.

4. **Reproducibility**
   - Respect seeds passed by the runner.
   - Avoid nondeterministic hacks unless justified and logged.

5. **Simplicity**
   - Prefer simple, explainable changes.
   - A small improvement from deleting code or simplifying the model is valuable.
   - A tiny improvement from a large brittle model should usually be rejected.

6. **Safety and scope**
   - This is offline benchmark research only.
   - Do not write code for online BCI use, robot control, clinical deployment, or live human interaction.

## Run command

For a single candidate experiment on subject 1:

```bash
uv run python run_experiment.py --dataset bci2a --subject 1 --budget-minutes 10
```

For a smoke test only, when a human explicitly permits running code:

```bash
uv run python run_experiment.py --dataset bci2a --subject 1 --budget-minutes 1 --smoke
```

Do not run experiments unless the human explicitly asks you to run them.

## Metric extraction

The runner prints a final JSON line beginning with:

```text
AUTORESEARCH_RESULT
```

Example:

```json
{"status":"ok","dataset":"bci2a","subject":1,"val_accuracy":0.52,"val_kappa":0.36,"test_accuracy":0.49,"test_kappa":0.32,"latency_ms":3.8,"train_seconds":421.0}
```

Use `val_kappa` for keep/discard. Use `val_accuracy`, `latency_ms`, and `train_seconds` as guardrails/secondary diagnostics.

## Logging schema

Append each attempt to `results.tsv` using this schema:

```text
timestamp	commit	dataset	subject	val_accuracy	val_kappa	test_accuracy	test_kappa	latency_ms	train_seconds	status	description
```

## Keep/discard rule

Before each attempt:

1. Modify only `model.py`.
2. Commit the candidate change to git with a concise message.
3. Run the benchmark command.
4. Parse the `AUTORESEARCH_RESULT` JSON.
5. Append one row to `results.tsv`.

Keep the commit only if all of the following are true:

- `status == "ok"`
- `val_kappa` improves over the best accepted result by at least `0.005`
- `latency_ms < 100`
- `train_seconds <= 600`
- No leakage warnings/errors occurred
- The implementation is not needlessly complex

Discard and reset to the previous accepted commit if:

- The run crashes
- The metric worsens or fails to improve meaningfully
- Any guardrail fails
- The change requires editing immutable files
- The improvement appears to be an evaluator exploit or data leakage

If validation kappa ties within `0.005`, keep the simpler/faster model only if the code is clearly simpler and latency/training time improve.

## Crash policy

If a candidate crashes because of a small implementation bug in `model.py`, you may fix it once and rerun the same idea.

If it crashes again, log the failure and reset.

Never fix crashes by changing immutable files.

## Plateau policy

If 10 consecutive experiments fail to improve, switch axes:

- architecture → preprocessing
- preprocessing → augmentation
- augmentation → optimizer/training strategy
- single-subject tuning → cross-subject/shared representation, if supported
- complex model → simpler baseline/regularization

## Human review

Accepted diffs are hypotheses, not final results. Before any claim or deployment, a human must:

- Inspect accepted diffs
- Rerun across all 9 BCI2a subjects
- Check hidden/final test performance
- Compare against EEGNet/ShallowConvNet/CSP baselines
- Confirm no leakage
- Confirm latency and training-budget constraints
