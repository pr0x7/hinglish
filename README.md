# Speaker context for emotion recognition in code-mixed Hinglish

This project classifies the emotion of a written Hindi–English dialogue turn. It fine-tunes HingBERT on the MaSaC dialogues from SemEval-2024 EDiReF Task A. Four input conditions use the same eligible targets: the current turn alone, with the speaker’s previous turn, with another speaker’s previous turn, or with both (same speaker first).

## Setup

Use Python 3.11 or later. Run the following in a terminal:

```bash
git clone https://github.com/pr0x7/hinglish.git
cd hinglish
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,analysis]'
bash scripts/download_data.sh
python -m experiment prepare --strict-hashes
python -m pytest -q
```

Preparation verifies the three official split files against the hashes in [the configuration](config/default.yaml). The first training run downloads the pinned HingBERT checkpoint.

## Train and evaluate

For a small end-to-end check:

```bash
python -m experiment train --pilot --device cpu
python -m experiment evaluate --pilot
```

For the full experiment (four conditions, seeds 13, 42 and 87):

```bash
DEVICE=cuda PYTHON=python bash scripts/run_grid.sh
python -m experiment evaluate
```

Use `DEVICE=mps` on Apple Silicon or `DEVICE=cpu` for CPU training. Rerunning the grid resumes interrupted runs and skips completed ones. Each run writes its checkpoint, predictions and settings under `results/runs/`. Evaluation writes scores, per-class results and paired dialogue-bootstrap contrasts to `results/runs/tables/`.

## Reproduce the follow-up analyses

After full-grid evaluation, package your generated tables and predictions for the analysis scripts. These commands use the `zip` utility.

```bash
(cd results/runs/tables && zip -q ../../../hinglish-results.zip *.csv)
(cd results/runs && zip -q ../../hinglish-predictions.zip *_s*/predictions.csv)
python error_analysis/analyze.py
python error_analysis/distance_sensitivity.py
python -m experiment adjust
```

The first two scripts write the per-turn error audit and distance sensitivity tables under `error_analysis/`. The last command evaluates validation-tuned logit adjustment using the three condition/seed pairs specified in the configuration and writes to `results/logit_adjustment/`.
