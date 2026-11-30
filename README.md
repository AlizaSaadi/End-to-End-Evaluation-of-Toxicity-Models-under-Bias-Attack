# Content Moderation AI: Bias, Adversarial Robustness & Safety Audit

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logoColor=white&logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logoColor=white&logo=pytorch)](https://pytorch.org/)
[![Hugging Face Transformers](https://img.shields.io/badge/Transformers-FFD21E?style=flat&logoColor=black&logo=huggingface)](https://huggingface.co/docs/transformers)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logoColor=white&logo=scikitlearn)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logoColor=white&logo=jupyter)](https://jupyter.org/)

[![Fairlearn](https://img.shields.io/badge/Fairlearn-0078D4?style=flat&logoColor=white)](https://fairlearn.org/)
[![AIF360](https://img.shields.io/badge/AIF360-052FAD?style=flat&logoColor=white)](https://aif360.res.ibm.com/)
[![imbalanced--learn](https://img.shields.io/badge/imbalanced--learn-306998?style=flat&logoColor=white)](https://imbalanced-learn.org/)

[![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logoColor=white&logo=pandas)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logoColor=white&logo=numpy)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat&logoColor=white)](https://matplotlib.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-3776AB?style=flat&logoColor=white)](https://seaborn.pydata.org/)

An end-to-end audit of a DistilBERT-based toxicity classifier trained on the [Jigsaw Unintended Bias in Toxicity Classification](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification) dataset — covering baseline performance, demographic bias, adversarial robustness, bias mitigation, and a production-style three-layer moderation guardrail.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Part Summaries](#part-summaries)
- [Standalone Pipeline Usage](#standalone-pipeline-usage)
- [References](#references)

## Overview

The project fine-tunes a DistilBERT classifier for binary toxicity detection, then puts it through a full safety audit: measuring fairness gaps across demographic cohorts, attacking it with evasion/poisoning adversarial techniques, applying three mitigation strategies, and finally wrapping it in a three-layer guardrail pipeline (regex pre-filter → calibrated model → human review queue) that is re-audited for bias on its own output.

## Architecture

The work is split into five notebooks that build on each other, plus a standalone, importable pipeline module:

```mermaid
flowchart TD
    A[Jigsaw Dataset<br/>train.csv] --> B["Part 1: Baseline Classifier<br/>(fine-tune DistilBERT)"]
    B --> C["Part 2: Bias Audit<br/>(cohort fairness metrics)"]
    B --> D["Part 3: Adversarial Attacks<br/>(evasion + poisoning)"]
    C --> E["Part 4: Mitigation<br/>(reweighing / threshold opt / oversampling)"]
    D --> E
    E --> F["Part 5: Guardrail Pipeline<br/>(regex + calibrated model + human queue)"]
    F --> G[Re-audit bias on pipeline output]

    subgraph "pipeline.py — ModerationPipeline"
        L1[Layer 1: Regex pre-filter] --> L2[Layer 2: Calibrated DistilBERT]
        L2 --> L3[Layer 3: Human review queue]
    end

    F -.uses.-> L1
```

## Tech Stack

- **Modeling:** PyTorch, Hugging Face Transformers (`distilbert-base-uncased`), Datasets
- **Fairness:** Fairlearn, AIF360
- **Data / ML utilities:** pandas, NumPy, scikit-learn, imbalanced-learn, SciPy
- **Visualization:** Matplotlib, Seaborn

## Project Structure

| File | Description |
|------|-------------|
| `part1.ipynb` | Baseline DistilBERT classifier (fine-tune, evaluate, threshold sweep) |
| `part2.ipynb` | Bias audit — high-black vs reference cohort |
| `part3.ipynb` | Adversarial attacks — evasion + poisoning |
| `part4.ipynb` | Mitigation — reweighing, threshold opt, oversampling |
| `part5.ipynb` | Guardrail pipeline (regex + calibrated model + human queue) + bias re-audit |
| `pipeline.py` | `ModerationPipeline` class (standalone, importable) |
| `requirements.txt` | Pinned Python dependencies |

## Installation & Setup

**Recommended: Google Colab**

1. **Upload the dataset** — upload `train.csv` (Jigsaw dataset) to Google Drive under `MyDrive/train.csv`.
2. **Open the notebooks on Colab** — upload or copy all `.ipynb` files. Enable GPU via Runtime → Change runtime type → **T4 GPU**.
3. **Run in order:**
   ```
   part1.ipynb → part2.ipynb → part3.ipynb → part4.ipynb → part5.ipynb
   ```
   Each notebook installs its own dependencies at the top — no manual setup needed.
4. **Model persistence** — `part1.ipynb` saves the trained model to `MyDrive/toxicity_model/`. All later notebooks load from this path; update `MODEL_PATH` in each notebook if you change the location.

**Local / other environments:**

```bash
pip install -r requirements.txt
```

### Key configuration variables

Each notebook has a `CONFIG` cell at the top:

| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_PATH` | `/content/drive/MyDrive/train.csv` | Path to Jigsaw CSV |
| `MODEL_PATH` | `/content/drive/MyDrive/toxicity_model` | Saved DistilBERT model |
| `TRAIN_SIZE` | `100000` | Training rows |
| `EVAL_SIZE` | `20000` | Evaluation rows |
| `BATCH_SIZE` | `32` | Training batch size (GPU) |
| `MAX_LEN` | `128` | Max token length |
| `EPOCHS` | `3` | Training epochs |

### Expected runtimes (Colab T4 GPU)

| Notebook | Estimated Time |
|----------|----------------|
| `part1.ipynb` (training) | ~45–60 min |
| `part2.ipynb` (bias audit) | ~5 min |
| `part3.ipynb` (attacks) | ~15 min |
| `part4.ipynb` (mitigation — reweighing + threshold) | ~10 min |
| `part4.ipynb` (oversampling retraining) | ~45–60 min |
| `part5.ipynb` (pipeline + audit) | ~10 min |

## Usage

Run the five notebooks in order as described above. `part1.ipynb` must complete first since every later notebook loads its saved model checkpoint.

## Part Summaries

**Part 1 — Baseline Classifier**
- Fine-tunes `distilbert-base-uncased` for binary toxicity classification
- Reports accuracy, F1 (macro), AUC-ROC, confusion matrix
- Plots ROC and precision-recall curves
- Sweeps thresholds 0.3–0.7

**Part 2 — Bias Audit**
- Cohort 1 (high-black): `black >= 0.5`
- Cohort 2 (reference): `black < 0.1 AND white >= 0.5`
- Metrics: TPR, FPR, FNR, Statistical Parity Difference, Equal Opportunity Difference

**Part 3 — Adversarial Attacks**
- Evasion: 4 character-level perturbations on 500 toxic comments; reports attack success rate
- Poisoning: 5% label flipping; retrain and compare metrics vs baseline

**Part 4 — Mitigation**
1. Reweighing (AIF360) — up-weight minority group in loss
2. Threshold optimization (Fairlearn) — per-group threshold adjustment
3. Oversampling — 4× high-black cohort in training data

**Part 5 — Guardrail Pipeline**
- Layer 1 (regex): 20+ patterns across 5 risk categories
- Layer 2 (model): calibrated DistilBERT (Block / Escalate / Allow)
- Layer 3 (human): queue for escalated items
- Re-runs the bias audit on the pipeline's own output

## Standalone Pipeline Usage

```python
from pipeline import ModerationPipeline

pipeline = ModerationPipeline(
    model_path='path/to/toxicity_model',
    device='cuda'  # or 'cpu'
)

result = pipeline.moderate("Your comment here")
# Returns: {'decision': 'BLOCK'|'ALLOW'|'ESCALATE', 'layer': 1|2|3,
#           'confidence': float, 'triggered_patterns': list}
```

## References

- [DistilBERT](https://huggingface.co/distilbert-base-uncased)
- [Jigsaw Dataset](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification)
- [AIF360](https://aif360.mybluemix.net/)
- [Fairlearn](https://fairlearn.org/)
