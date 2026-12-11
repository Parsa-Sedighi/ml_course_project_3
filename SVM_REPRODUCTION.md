# Reproducing the 45-feature SVM (Parsa Sedighi)

These steps rebuild the data, train the linear SVM on the proposal's 45 URL features and check that you get the results in `results/svm/`. What the model does and what the results mean is in the "SVM model" section of [README.md](README.md#svm-model).

Everything runs on a CPU. Training and testing take under a minute, and the optional cross-validation (step 5) takes about 90 minutes. Run every command from the repository's top folder.

## 1. Install

Use Python 3.11.

```
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install kagglehub pandas==3.1.1 numpy==2.4.6 scikit-learn==1.9.1 matplotlib==3.11.2 tldextract==5.4.0
```

The committed results came from these versions. With other versions the numbers may differ slightly (see "If your numbers differ"). `pip install -r requirements.txt` also works, but it installs PyTorch as well, which only the CNN-LSTM needs.

## 2. Build the data

```
python src/data_prep/data_prep.py      # download both Kaggle datasets, write data/clean/urls.csv
python src/data_prep/make_splits.py    # split it by host into data/clean/train.csv, val.csv and test.csv
```

- `data_prep.py` should report `final: 725,326 unique URLs`. `make_splits.py` should print 491,183 rows for train, 126,394 for val and 107,749 for test. If your counts differ, your data differs, and so will the results.
- kagglehub downloads public datasets without logging in. If a download is refused, set up a Kaggle API token as described in the kagglehub docs. If the raw CSVs are already in `data/raw/`, `python src/data_prep/data_prep.py --no-download` skips the download.
- `data_prep.py` downloads the latest version of each dataset. The results came from version 1 of both: [sid321axn/malicious-urls-dataset](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) and [siddharthkumar25/malicious-and-benign-urls](https://www.kaggle.com/datasets/siddharthkumar25/malicious-and-benign-urls).

## 3. Train, calibrate and test

```
python src/parsa/svm_model.py
```

This takes under a minute and up to 2.4 GB of memory. The script:
1. reads the settings in `results/svm_tuning/best_params.json`: C=0.001, squared hinge loss and balanced class weights;
2. fits the 45-feature extractor (`src/data_prep/url_features.py`) and a `LinearSVC` on train, with seed 42;
3. fits Platt scaling and picks the decision threshold on val;
4. scores test once.

It writes `metrics.json`, the figures, the error lists, the feature weights and the saved model (`svm_model.joblib`) to `results/svm/`, replacing the committed copies (`git checkout -- results/svm` restores them).

These two lines of its output should match:

```
threshold chosen on validation: 0.42 (an SVM score of 0.037)
TEST (threshold 0.42): acc 0.7447  precision 0.7542  recall 0.5835  F1 0.6580  FPR 0.1381  ROC-AUC 0.7934
```

On the machine that produced the committed results, a rerun changed only the timings in `metrics.json`. Every other file came out byte for byte the same. Timings depend on the machine.

For a quick check that everything runs, `python src/parsa/svm_model.py --sample 5000` uses 5,000 URLs per split and writes to `results/svm_smoke/`.

## 4. Error analysis (optional)

```
python src/parsa/svm_error_analysis.py
```

This takes about 5 seconds. It needs the data from step 2 and the saved model, which is committed, so step 3 doesn't have to run first. It writes `results/svm/error_analysis.txt`: errors by host, URL patterns, doubtful labels, and how single URLs got their scores. The error counts in the README and the report come from it.

## 5. Cross-validation (optional)

```
python src/parsa/tune_svm.py
```

This takes about 90 minutes: 87 on the machine below, 85 of them for the hinge loss. It uses the train split only, with 3 folds grouped by host:
- stage 1 tries C = 0.001, 0.01, 0.1, 1 and 10 with the squared hinge and hinge losses, all with balanced class weights;
- stage 2 tries the stage-1 winner without class weights.

It rewrites `cv_results.csv`, `best_params.json` and `cv_f1.png` in `results/svm_tuning/`. It should choose C=0.001, squared hinge loss and balanced class weights, with a mean F1 of 0.6595.

You don't need this step to reproduce the test results, because step 3 reads the committed `best_params.json`. If you do run it, run step 3 again afterwards.

`python src/parsa/tune_svm.py --sample 20000` is a quick check that writes to `results/svm_smoke/`. `--plot-only` redraws `cv_f1.png` from `cv_results.csv`.

## Using the saved model

`results/svm/svm_model.joblib` holds the fitted feature extractor, the calibrated SVM and the threshold. To score your own URLs without retraining, run this from the repository's top folder:

```python
import sys

import joblib
import pandas as pd

sys.path.insert(0, "src/data_prep")
from data_prep import normalize_urls
from url_features import FeatureSpace

model = joblib.load("results/svm/svm_model.joblib")
features = FeatureSpace.from_state(model["features"])
urls = normalize_urls(pd.Series(["https://www.wikipedia.org/wiki/Support_vector_machine",
                                 "http://login-verify.example.ru/index.php?option=com_users&view=login&return=1&id=2"]))
prob = model["calibrated_svm"].predict_proba(features.transform(urls))[:, 1]
print(prob.round(3), prob >= model["threshold"])
```

It prints `[0.318 0.862] [False  True]`: each URL's probability of being malicious, and whether it reaches the threshold of 0.42. `normalize_urls` prepares raw URLs the way `data_prep.py` prepared the training data.

The file is a pickle of scikit-learn objects, so load it with scikit-learn 1.9.1. Only load model files from a source you trust, because loading a pickle can run code.

## If your numbers differ

- **Different data.** Check the row counts in step 2. A new version of either Kaggle dataset would change them.
- **Different library versions.** `src/data_prep/url_features.py` finds each host's top-level domain with the list of domain endings that ships with tldextract. Another tldextract version can therefore split some hosts differently. Other versions of scikit-learn, numpy or pandas may also change the last digits.
- **No `best_params.json`.** Without it, `svm_model.py` falls back to C=1 and prints `baseline (no best_params.json yet)` after its settings. The numbers will then not match exactly.
- **A changed feature extractor.** The results come from `src/data_prep/url_features.py` as it is in this repository. Its content last changed in commit 83506c9; commit 235beb1 only moved it.

## Machine and versions used

- **Machine:** Windows 11, Intel Core Ultra 7 265F (20 logical CPUs), 32 GB RAM, no GPU.
- **Software:** Python 3.11.9, scikit-learn 1.9.1, numpy 2.4.6, scipy 1.17.1, pandas 3.1.1, matplotlib 3.11.2, joblib 1.6.0, tldextract 5.4.0 and kagglehub 1.0.3.

`results/svm/metrics.json` also records the main versions, under "environment".
