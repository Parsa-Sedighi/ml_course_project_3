# Reproducing the Random Forest Model (Seth Blancahrd)

Step-by-step instructions to reproduce the tuned Random Forest model, and evaluation metrics on a fresh machine.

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

## 3. Train & Evaluate the Random Forest Model

Run the following command to run the hyperparameter tuning and training of the model on the training and validation datasets.
``` bash
python src/random_forest_model.py
```

## 4. Expected Outputs

All final artifacts are written to `results/random_forest/`:

- `random_forest_best.csv` - output metrics of acuracy, precision, recall, F1 score, and cross entropy loss for validation and testing datasets on the best model
- `random_forest_hyperparameters.csv` - ouput metrics of acuracy, precision, recall, F1 score, and cross entropy loss on the validation set for each hyperparameter tuning
- `random_forest.joblib` - stored parameters for the classifier using joblib which can be used to run the model with other scripts
    - This is not included in the github as the file is 1.5 GB in size
