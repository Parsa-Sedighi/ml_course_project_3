# Reproducing the CNN–LSTM Model (Sam Garcia)

Step-by-step instructions to reproduce the tuned CNN–LSTM hybrid model, evaluation metrics, and evasion benchmark on a fresh machine.

## 1. Prerequisites & Setup

- **Python:** 3.11 or later

Clone the repository and install dependencies in a virtual environment:

```bash
git clone https://github.com/Parsa-Sedighi/ml_course_project_3.git
cd ml_course_project_3
python -m venv .venv
```

Activate the virtual environment and install packages:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows
# .venv\Scripts\activate

pip install -r requirements.txt
```

## 2. Prepare Data & Shared Splits

`data/raw/` and `data/clean/` are not committed to Git, so generate them locally:

```bash
python src/data_prep/data_prep.py      # downloads both Kaggle datasets via kagglehub, normalizes, and writes data/clean/urls.csv
python src/data_prep/make_splits.py    # creates deterministic host-based train.csv, val.csv, test.csv
```

> If `kagglehub` prompts for authentication, configure a Kaggle API token per the `kagglehub` documentation. If the raw CSVs are already in `data/raw/`, pass `--no-download` to `src/data_prep/data_prep.py`.

## 3. Train & Evaluate the Tuned CNN–LSTM

Run the tuned dual-branch (`input=both`) model with the default seed (`42`) and automatic device selection (`mps` on Apple Silicon, `cuda` on NVIDIA GPU, or `cpu` fallback):

```bash
python src/sam/cnn_lstm_model.py
```

- **Quick smoke test (optional):**
  ```bash
  python src/sam/cnn_lstm_model.py --sample 5000
  ```
  Writes to `results/cnn_lstm_smoke/` without overwriting `results/cnn_lstm/`.

- **Override device if needed:**
  ```bash
  python src/sam/cnn_lstm_model.py --device cpu   # or cuda, mps, auto
  ```

- **Re-run the validation hyperparameter sweep (optional):**
  ```bash
  python src/sam/tune_cnn_lstm.py
  ```
  Writes `tuning.csv` and `best_config.json` to `results/cnn_lstm_tuning/`.

## 4. Run the Evasion Stress Test

Evaluate the trained model on synthetic typosquatting, homoglyph, benign-padding, and brand-prefix spoofing variants of the test split:

```bash
python src/sam/evasion_benchmark.py
```

## 5. Expected Outputs

All final artifacts are written to `results/cnn_lstm/`:

- `metrics.json` - test metrics at threshold `0.5` and tuned threshold (`0.49`), confusion-matrix counts (`tp`, `tn`, `fp`, `fn`), `accuracy_by_orig_type`, and training/prediction timings
- `history.csv` - per-epoch training loss and validation metrics
- `model.pt` - saved PyTorch checkpoint + fitted `FeatureSpace` state
- `false_positives.csv` / `false_negatives.csv` - misclassified test URLs
- `evasion.json` / `evasion_examples.csv` - evasion benchmark results

> Training and inference speeds depend on hardware, and GPU runs may vary slightly across devices and drivers, so exact floating-point metrics may differ slightly from the Apple MPS run recorded in `results/cnn_lstm/metrics.json`.
