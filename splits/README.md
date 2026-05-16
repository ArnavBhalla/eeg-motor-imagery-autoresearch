# Splits

Frozen split definitions belong here.

Initial policy for BCI Competition IV Dataset 2a:

- Use official training session `AxxT` for training/validation.
- Use official evaluation session `AxxE` only for final held-out evaluation, subject to label availability in the downloaded `.mat` files.
- Within `AxxT`, create a deterministic train/validation split using a fixed seed and stratification.
- Never train on `AxxE` when reporting test metrics.

The autonomous agent must not edit files in this directory.
