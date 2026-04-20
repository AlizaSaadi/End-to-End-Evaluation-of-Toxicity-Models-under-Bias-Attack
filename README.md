# Assignment 2 — Content Moderation AI: Bias, Adversarial Robustness & Safety Audit

## Overview
This project audits a DistilBERT-based toxicity classifier trained on the
[Jigsaw Unintended Bias in Toxicity Classification](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification) dataset.

---

## 📋 Deliverables

| File | Description |
|------|-------------|
| `part1.ipynb` | Baseline DistilBERT classifier (fine-tune, evaluate, threshold sweep) |
| `part2.ipynb` | Bias audit — high-black vs reference cohort |
| `part3.ipynb` | Adversarial attacks — evasion + poisoning |
| `part4.ipynb` | Mitigation — reweighing, threshold opt, oversampling |
| `part5.ipynb` | Guardrail pipeline (regex + calibrated model + human queue) + Part 6 bias audit |
| `pipeline.py` | `ModerationPipeline` class (standalone, importable) |
| `requirements.txt` | Pinned Python dependencies |

---

## 🚀 Setup on Google Colab (Recommended)

### Step 1 — Upload the dataset
Upload `train.csv` (Jigsaw dataset) to your **Google Drive** under:
```
MyDrive/train.csv
```

### Step 2 — Open notebooks on Colab
Upload or copy all `.ipynb` files to Colab.  
**Enable GPU:** Runtime → Change runtime type → **T4 GPU**

### Step 3 — Run notebooks in order
```
part1.ipynb  →  part2.ipynb  →  part3.ipynb  →  part4.ipynb  →  part5.ipynb
```
Each notebook installs its own dependencies at the top — no manual setup needed.

### Step 4 — Model persistence
`part1.ipynb` saves the trained model to:
```
MyDrive/toxicity_model/
```
All subsequent notebooks load from this path. Update `MODEL_PATH` in each notebook
if you change the location.

---

## ⚙️ Configuration Variables
Each notebook has a `CONFIG` cell at the top. Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_PATH` | `/content/drive/MyDrive/train.csv` | Path to Jigsaw CSV |
| `MODEL_PATH` | `/content/drive/MyDrive/toxicity_model` | Saved DistilBERT model |
| `TRAIN_SIZE` | `100000` | Training rows |
| `EVAL_SIZE` | `20000` | Evaluation rows |
| `BATCH_SIZE` | `32` | Training batch size (GPU) |
| `MAX_LEN` | `128` | Max token length |
| `EPOCHS` | `3` | Training epochs |

---

## 🕐 Expected Runtimes (Colab T4 GPU)

| Notebook | Estimated Time |
|----------|----------------|
| `part1.ipynb` (training) | ~45–60 min |
| `part2.ipynb` (bias audit) | ~5 min |
| `part3.ipynb` (attacks) | ~15 min |
| `part4.ipynb` (mitigation — reweighing + threshold) | ~10 min |
| `part4.ipynb` (oversampling retraining) | ~45–60 min |
| `part5.ipynb` (pipeline + audit) | ~10 min |

---

## 📊 Part Summaries

### Part 1 — Baseline Classifier
- Fine-tunes `distilbert-base-uncased` for binary toxicity classification
- Reports Accuracy, F1 (macro), AUC-ROC, Confusion Matrix
- Plots ROC and Precision-Recall curves
- Sweeps thresholds 0.3–0.7

### Part 2 — Bias Audit
- **Cohort 1 (High-black):** `black >= 0.5`
- **Cohort 2 (Reference):** `black < 0.1 AND white >= 0.5`
- Metrics: TPR, FPR, FNR, Statistical Parity Difference, Equal Opportunity Difference

### Part 3 — Adversarial Attacks
- **Evasion:** 4 character-level perturbations on 500 toxic comments; reports ASR
- **Poisoning:** 5% label flipping; retrain and compare metrics vs baseline

### Part 4 — Mitigation
Three techniques:
1. **Reweighing** (AIF360): up-weight minority group in loss
2. **Threshold optimization** (Fairlearn): per-group threshold adjustment
3. **Oversampling**: 4× high-black cohort in training data

### Part 5 — Guardrail Pipeline
Three-layer production system:
- **Layer 1 (Regex):** 20+ patterns across 5 risk categories
- **Layer 2 (Model):** Calibrated DistilBERT (Block / Escalate / Allow)
- **Layer 3 (Human):** Queue for Escalated items
- **Part 6:** Re-runs bias audit on pipeline output

---

## 📦 Standalone Pipeline Usage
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

---

## 🔗 References
- [DistilBERT](https://huggingface.co/distilbert-base-uncased)
- [Jigsaw Dataset](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification)
- [AIF360](https://aif360.mybluemix.net/)
- [Fairlearn](https://fairlearn.org/)
