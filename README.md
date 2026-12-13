# Imbalanced Data & Validation Stability Experiments

Two small, reproducible experiments that show why the order of SMOTE matters and why K-Fold gives a more stable estimate than a single hold-out split.

## What this repository shows

1. **Data leakage with SMOTE.** If you apply SMOTE before the train/test split, the test set becomes synthetic and balanced. The model looks excellent (Accuracy 0.964, Recall 0.963, F1 0.964), but the score is not real. If you split first and apply SMOTE only on the train set, the test set stays real (1,000 samples, 55 positives) and the honest score drops (Accuracy 0.949, Recall 0.636, F1 0.579).
2. **Hold-out vs Stratified K-Fold.** On the Wine dataset (178 samples, 13 features, 3 classes), a single 80/20 hold-out gives Accuracy from 0.806 to 0.972 (mean 0.906, std 0.047) over 10 seeds. Stratified 5-Fold gives 0.877 to 0.933 (mean 0.911, std 0.018). The mean is close, but K-Fold is about 2.7 times less variable.

## Results

### Experiment 1: SMOTE order

| Pipeline | Accuracy | Recall | F1 | Test set |
|---|---:|---:|---:|---|
| SMOTE on all data, then split (wrong) | 0.964 | 0.963 | 0.964 | 1,890 samples, 945 positives |
| Split first, SMOTE only on train (right) | 0.949 | 0.636 | 0.579 | 1,000 samples, 55 positives |

### Experiment 2: Hold-out vs K-Fold (Wine)

| Method | Min | Max | Mean | Std |
|---|---:|---:|---:|---:|
| Hold-out 80/20 | 0.806 | 0.972 | 0.906 | 0.047 |
| Stratified 5-Fold | 0.877 | 0.933 | 0.911 | 0.018 |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python experiment.py
```

The script prints a JSON summary and writes:

- `results/exp1_bar.png` — bar chart for experiment 1
- `results/exp2_lines.png` — line chart for experiment 2
- `results/results.json` — exact numbers

## Files

| File | Purpose |
|---|---|
| `experiment.py` | Clean, runnable script for both experiments |
| `demo.ipynb` | Original notebook with the same code and outputs |
| `requirements.txt` | Python dependencies |
| `results/` | Generated charts and JSON results |

## Key lesson

**Split first, resample only the train set.** Apply SMOTE (or any resampling) after the split and inside each cross-validation fold. Never touch the test set.

## خلاصه فارسی

- اگر SMOTE را قبل از تقسیم داده اعمال کنید، مجموعه Test آلوده می‌شود و نتیجه خیلی خوش‌بینانه است.
- همیشه اول Train/Test را جدا کنید، بعد SMOTE را فقط روی Train اعمال کنید.
- K-Fold پایدارتر از یک Hold-out ساده است.

## License

MIT
