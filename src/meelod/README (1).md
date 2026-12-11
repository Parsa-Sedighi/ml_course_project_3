# Reproduce the logistic regression URL classifier

**Meelod Hassan · CS 549 Group 3**

The [classifier](logistic_regression.py) uses 45 features extracted from URL text to predict a binary label (`0` = benign, `1` = malicious). Run the commands below from the repository root, the directory containing `src/` and `data/`. They work in a macOS or Linux terminal, including the VS Code terminal.

**Already have the environment and the team's three split CSVs?** This command trains the model and runs the held-out test.

```bash
python -m src.meelod.logistic_regression
```

## 1. Set up a fresh clone

Use Git and Python 3.12 or 3.14. The model runs on a CPU. The commands install the four model libraries at the versions used for the report, plus `kagglehub` to download the datasets.

```bash
git clone https://github.com/Parsa-Sedighi/ml_course_project_3.git
cd ml_course_project_3
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 tldextract==5.4.0 kagglehub==1.0.3
```

If you already cloned the repository, open a terminal in that copy and start with the virtual environment commands. The reference code revision is [`952615b`](https://github.com/Parsa-Sedighi/ml_course_project_3/tree/952615b). To reproduce that revision in a fresh clone, run `git checkout 952615b` after entering the repository.

## 2. Prepare the data

**Download from Kaggle.** These commands fetch both datasets, clean the URLs, and generate the splits.

```bash
python src/data_prep.py
python src/make_splits.py
```

**Use existing CSVs.** Put `malicious_phish.csv` and `urldata.csv` in `data/raw/`. If you extracted both files into your Downloads folder, this sequence copies them and builds the same splits.

```bash
mkdir -p data/raw
cp ~/Downloads/malicious_phish.csv ~/Downloads/urldata.csv data/raw/
python src/data_prep.py --no-download
python src/make_splits.py
```

The first script cleans and deduplicates the combined dataset to 725,326 unique URLs. The second assigns each host to one split. Check its printed row counts against this table before comparing model scores.

| File | Expected URLs | Purpose |
| --- | ---: | --- |
| `data/clean/train.csv` | 491,183 | Fit the features and model |
| `data/clean/val.csv` | 126,394 | Compare decision thresholds |
| `data/clean/test.csv` | 107,749 | Evaluate the selected threshold |

## 3. Train the model and run the held-out test

```bash
python -m src.meelod.logistic_regression
```

The script fits the feature scaling, top 25 top-level domains, and logistic regression model on the training URLs. It uses `C=1.0` and `max_iter=1000`. It then prints validation metrics for six thresholds from 0.50 down to 0.25. In the reference run, **0.45** had the highest validation F1 (**0.6080**). The script uses that fixed threshold for the final test and flags a URL when its estimated malicious probability is at least 0.45.

The final test results appear below the validation table. The original MacBook Pro run with Python 3.14 produced this output.

```text
Final test results (107,749 URLs, threshold 0.45)
Accuracy:  0.7413
Precision: 0.7503
Recall:    0.5773
F1:        0.6526
```

A fresh run on Linux with Python 3.12 reproduced the same split sizes, winning threshold, accuracy, and F1 at the precision shown. Test precision was 0.7502 and recall was 0.5774. Small numerical differences across machines can change a few predictions near the cutoff.

The Mac run's table by original URL type shows **53,695** benign URLs classified correctly and **8,712** false alarms. Across the four malicious rows, the model detected **26,178** and missed **19,164**. The script also prints the five strongest positive and negative feature weights. Training and prediction timings exclude feature extraction and vary by machine.

## 4. Test a URL of your own

To keep the fitted model available after evaluation, run the same module interactively. Each invocation fits a fresh model in memory.

```bash
python -i -m src.meelod.logistic_regression
```

When the Python prompt (`>>>`) appears, paste the following lines. Replace the example with your URL. This uses the project's normalization and reads the URL as text without visiting the address.

```python
from src.data_prep import normalize_urls
url = "https://www.example.org/guide/"
normalized = normalize_urls(pd.Series([url]))
probability = model.predict_proba(features.transform(normalized))[0, 1]
label = "malicious" if probability >= final_threshold else "benign"
print(f"{label} (estimated probability of malicious: {probability:.4f})")
```

The Linux verification run printed `benign (estimated probability of malicious: 0.3618)` for this example. Repeat from `url = ...` to score another address with the same model. Type `exit()` to return to the terminal.
