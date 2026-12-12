# ml_course_project_3: Malicious URL detection

CS549 Group 3: Seth Blanchard, Sam Garcia, Parsa Sedighi and Meelod Hassan.

We classify URLs as benign (0) or malicious (1) with four models: logistic regression, a linear SVM and a random forest on 45 features extracted from each URL, and a CNN-LSTM that reads the URL's characters as well as the same 45 features. The data comes from two public Kaggle datasets, merged into 725,326 unique URLs and split by host into training, validation and test sets.

This README is a complete guide to reproducing all four models from a fresh copy of the project. Each model also has its own guide with more detail (see [Detailed guides](#detailed-guides)).

**Contents**
- [Results you should get](#results-you-should-get)
- [Before you start](#before-you-start)
- [1. Set up](#1-set-up)
- [2. Build the data](#2-build-the-data)
- [3. Logistic regression (Meelod Hassan)](#3-logistic-regression-meelod-hassan)
- [4. Linear SVM (Parsa Sedighi)](#4-linear-svm-parsa-sedighi)
- [5. Random forest (Seth Blanchard)](#5-random-forest-seth-blanchard)
- [6. CNN-LSTM (Sam Garcia)](#6-cnn-lstm-sam-garcia)
- [7. Check your results](#7-check-your-results)
- [8. If your numbers differ](#8-if-your-numbers-differ)
- [Detailed guides](#detailed-guides) · [Project layout](#project-layout)
- Project details: [Data](#data) · [CNN-LSTM model](#cnn-lstm-model) · [SVM model](#svm-model) · [Known label noise](#known-label-noise) · [Libraries](#libraries)

## Results you should get

Every model is trained on `train`, tuned on `val` and scored once on `test`: 107,749 URLs from hosts that never appear in training.

| Model (author) | Command | Time on a CPU | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic regression (Meelod Hassan) | `python -m src.meelod.logistic_regression` | 20 s | 0.7413 | 0.7503 | 0.5773 | 0.6526 |
| Linear SVM (Parsa Sedighi) | `python src/parsa/svm_model.py` | 30 s | 0.7447 | 0.7542 | 0.5835 | 0.6580 |
| Random forest (Seth Blanchard) | `python src/random_forest_model.py` | 11 min | 0.8005 | 0.8026 | 0.6975 | 0.7464 |
| CNN-LSTM (Sam Garcia) | `python src/sam/cnn_lstm_model.py` | 31 min | 0.8633 | 0.8530 | 0.8157 | 0.8340 |

- The times are from a desktop with a 20-thread CPU and no GPU. The random forest took about an hour on a laptop CPU, and the CNN-LSTM trained in 196 seconds (about 3 minutes) on an Apple GPU.
- The CNN-LSTM's numbers come from Sam's Apple GPU run. Retraining it on another device gives close but different numbers (see [section 6](#6-cnn-lstm-sam-garcia)).
- **Verified on 2026-12-11** by following this guide on a fresh copy of the project, on Windows 11 (Intel Core Ultra 7 265F, 20 logical CPUs, 32 GB RAM, no GPU) with Python 3.11.9. The data, logistic regression, SVM and random forest reproduced the numbers above exactly, and the evasion test on the included CNN-LSTM model reproduced the included results.

## Before you start

- **Python 3.11.** The results were verified with Python 3.11.9 and the library versions in step 1.
- **A CPU is enough** for every model. A GPU only speeds up the CNN-LSTM.
- **About 45 minutes** for everything on a CPU, most of it the CNN-LSTM and the random forest.
- **About 3 GB of disk**, including 1.5 GB for the random forest's saved model.
- **Internet access** to install the libraries and download the datasets (about 26 MB).
- Run every command from the project's top folder, the one that contains `src/` and `data/`.

## 1. Set up

Unzip the project and open a terminal in the unzipped folder, the one that contains `src/`, `data/` and this README. Create a virtual environment there:

```
python -m venv .venv
```

Check that `python --version` shows 3.11 first. On Windows with several versions installed, `py -3.11 -m venv .venv` picks 3.11.

Activate the environment:

```
.venv\Scripts\Activate.ps1      # Windows PowerShell (Command Prompt: .venv\Scripts\activate.bat)
source .venv/bin/activate       # macOS / Linux
```

Install the libraries at the versions the results were verified with:

```
pip install kagglehub==1.0.3 pandas==3.1.1 numpy==2.4.6 scipy==1.17.1 scikit-learn==1.9.1 joblib==1.6.0 matplotlib==3.11.2 tldextract==5.4.0 torch==2.15.0
```

- Only the CNN-LSTM needs `torch`. On Windows, pip installs PyTorch's CPU-only build. To train on an NVIDIA GPU there, install the CUDA build with the command on pytorch.org.
- `pip install -r requirements.txt` also works, but it installs the newest versions, which can change the last digits of the results.
- The four detailed guides list slightly different setups (the logistic regression's uses Python 3.12 or 3.14 and scikit-learn 1.10.0). This one environment reproduces all four models.

## 2. Build the data

```
python src/data_prep/data_prep.py      # download both Kaggle datasets, write data/clean/urls.csv (about 20 s)
python src/data_prep/make_splits.py    # split it by host into data/clean/train.csv, val.csv and test.csv (about 5 s)
```

Check the counts before going on. If they differ, your data differs, and so will every result:
- `data_prep.py` should report `final: 725,326 unique URLs` (428,030 benign and 297,296 malicious).
- `make_splits.py` should print 491,183 rows for train, 126,394 for val and 107,749 for test.

Notes:
- kagglehub downloads public datasets without logging in. If a download is refused, set up a Kaggle API token as described in the kagglehub documentation.
- The results come from version 1 of both datasets, [sid321axn/malicious-urls-dataset](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) and [siddharthkumar25/malicious-and-benign-urls](https://www.kaggle.com/datasets/siddharthkumar25/malicious-and-benign-urls). `data_prep.py` downloads the latest version.
- To work offline, put `malicious_phish.csv` and `urldata.csv` in `data/raw/` and run `python src/data_prep/data_prep.py --no-download`.
- The data is not included in the project; these two scripts create it. All four models read the same three split files, so they are compared on the same URLs.

## 3. Logistic regression (Meelod Hassan)

```
python -m src.meelod.logistic_regression
```

Run it as a module (`-m`) from the top folder. It takes about 20 seconds. The script fits the 45-feature extractor and `LogisticRegression` (C=1.0, up to 1,000 iterations) on `train`, compares six thresholds from 0.50 down to 0.25 on `val`, and scores `test` once at 0.45, the threshold with the best validation F1 (0.6080). It prints its results and writes no files. Its test results should read:

```
Final test results (107,749 URLs, threshold 0.45)
Accuracy:  0.7413
Precision: 0.7503
Recall:    0.5773
F1:        0.6526
```

It then prints the test predictions by original URL type (benign: 53,695 passed and 8,712 flagged) and the five strongest positive and negative feature weights. [LOGISTIC_REGRESSION_REPRODUCTION.md](LOGISTIC_REGRESSION_REPRODUCTION.md) shows how to score a URL of your own.

## 4. Linear SVM (Parsa Sedighi)

```
python src/parsa/svm_model.py
```

This takes under a minute and up to 2.4 GB of memory. The script reads the settings chosen by cross-validation from `results/svm_tuning/best_params.json` (C=0.001, squared hinge loss and balanced class weights), fits the feature extractor and a `LinearSVC` on `train` (seed 42), fits Platt scaling and picks the threshold on `val`, and scores `test` once. These two lines of its output should match:

```
threshold chosen on validation: 0.42 (an SVM score of 0.037)
TEST (threshold 0.42): acc 0.7447  precision 0.7542  recall 0.5835  F1 0.6580  FPR 0.1381  ROC-AUC 0.7934
```

It rewrites `results/svm/`: `metrics.json`, the figures (confusion matrix, ROC and precision-recall curves, calibration, feature weights), the error lists, `feature_weights.csv` and the saved model. A rerun changes only the timings in `metrics.json`.

Optional:
- `python src/parsa/svm_error_analysis.py` (about 5 s) rewrites `results/svm/error_analysis.txt`, the error breakdowns quoted in the report. It reads the included model, so it can also run before `svm_model.py`.
- `python src/parsa/tune_svm.py` (about 90 minutes) reruns the 3-fold cross-validation, grouped by host, that chose the settings. Its results are included, so you don't need it. If you run it, run `svm_model.py` again afterwards.
- `python src/parsa/svm_model.py --sample 5000` is a quick check on 5,000 URLs per split. It writes to `results/svm_smoke/`.

[SVM_REPRODUCTION.md](SVM_REPRODUCTION.md) has more detail, including how to score your own URLs with the saved model.

## 5. Random forest (Seth Blanchard)

```
python src/random_forest_model.py
```

This uses every CPU core and took about 11 minutes on a 20-thread desktop (about an hour on a laptop). The script runs the whole hyperparameter search. It tunes one setting at a time on `val` by cross-entropy loss (number of trees, maximum depth, minimum samples per split, minimum samples per leaf, maximum features) and carries each best value into the next stage, 23 forests in all. It then saves the best forest and scores `test`. The last lines it prints should be:

```
Best Hyperparameters: {'n_estimators': 601, 'max_depth': 25, 'min_samples_split': 4, 'min_samples_leaf': 1, 'max_features': 'sqrt', 'random_state': 42, 'n_jobs': -1}
Best Model | Loss: 0.4452 | F1: 0.7101
```

These are validation scores. The test scores are written to `results/random_forest/random_forest_best.csv` rather than printed. Its `Test` row should read accuracy 0.8005, precision 0.8026, recall 0.6975, F1 0.7464 and log loss 0.4114.

- The script appends its 23 search results to `results/random_forest/random_forest_hyperparameters.csv` instead of replacing the file. The 23 rows it adds at the end should match the first 23 rows under the header (some log losses differ in the 16th digit).
- It saves the best forest as `results/random_forest/random_forest.joblib`. The file is 1.5 GB and not included in the project.

## 6. CNN-LSTM (Sam Garcia)

**Evasion stress test first.** Training overwrites the included model, so run the stress test before training to check the included results:

```
python src/sam/evasion_benchmark.py
```

This takes about 20 seconds. It perturbs 3,000 correctly classified test URLs per experiment (seed 2024) and writes `results/cnn_lstm/evasion.json` and `evasion_examples.csv`. With the included model it should print:

```
model cnn_lstm (both), threshold 0.49
A/typo               n= 3000  flagged: 5.9%  mean prob change +0.044
A/homoglyph          n= 3000  flagged: 12.7%  mean prob change +0.089
A/spoof              n= 3000  flagged: 31.3%  mean prob change +0.244
B/typo               n= 3000  still detected: 95.7%  mean prob change -0.014
B/homoglyph          n= 3000  still detected: 97.3%  mean prob change +0.002
B/benign_padding     n= 3000  still detected: 97.2%  mean prob change -0.001
B/brand_prefix       n= 3000  still detected: 92.6%  mean prob change -0.053
```

The "A" experiments turn benign URLs into look-alikes (the share flagged). The "B" experiments disguise malicious URLs (the share still detected).

**Train and evaluate:**

```
python src/sam/cnn_lstm_model.py
```

The script picks the device itself: an NVIDIA GPU, then an Apple GPU, then the CPU (`--device cpu`, `cuda` or `mps` forces one). It trains the tuned configuration, the character branch plus the 45 features, for up to 6 epochs with early stopping on validation F1 (patience 2) and seed 42. It then picks the threshold on `val`, scores `test` once and rewrites `results/cnn_lstm/` (`metrics.json`, `history.csv`, `model.pt` and the error lists). Training took 196 seconds on Sam's Apple GPU and 28 minutes on the 20-thread CPU, where the whole run took 31 minutes. Sam's run printed:

```
TEST (threshold 0.49): acc 0.8633  precision 0.8530  recall 0.8157  F1 0.8340  FPR 0.1021
```

Training a neural network does not give the same result on different devices: with the same seed, a CPU, an NVIDIA GPU and an Apple GPU produce different random numbers and slightly different arithmetic. On the CPU desktop, the same command printed:

```
TEST (threshold 0.58): acc 0.8725  precision 0.8471  recall 0.8504  F1 0.8487  FPR 0.1115
```

Expect numbers close to the included ones, but not the same. To get the included model and results back, copy `results/cnn_lstm/` from the zip again.

Optional:
- `python src/sam/cnn_lstm_model.py --sample 5000` is a quick check on 5,000 URLs per split. It writes to `results/cnn_lstm_smoke/`.
- `python src/sam/tune_cnn_lstm.py` reruns the validation sweep that chose the configuration: 16 training runs, about an hour on Sam's Apple GPU and much longer on a CPU. Its results are included in `results/cnn_lstm_tuning/`.

## 7. Check your results

The printed output is the main check: compare it with the expected output in sections 3 to 6. The SVM, random forest and CNN-LSTM scripts also rewrite the included results in `results/`. To compare those files, unzip a second copy of the project somewhere else and open the two versions side by side. After all the steps above, expect:
- `results/svm/metrics.json`: only the timing lines differ.
- `results/random_forest/random_forest_best.csv`: the same. `random_forest_hyperparameters.csv` has 23 new rows at the end (see [section 5](#5-random-forest-seth-blanchard)).
- `results/cnn_lstm/evasion.json` and `evasion_examples.csv`, if you ran the stress test before training: the same rates as in section 6. The stored probabilities differ only from about the 8th digit, because CPU and GPU arithmetic differ.
- `results/cnn_lstm/metrics.json`, `history.csv`, `model.pt` and the error lists: changed by retraining (see [section 6](#6-cnn-lstm-sam-garcia)).
- `results/random_forest/random_forest.joblib`: a new file, not in the zip.
- The logistic regression writes no files.

To get every included result back, unzip the project again.

## 8. If your numbers differ

- **Different counts in step 2:** your data differs, probably because a Kaggle dataset has a new version.
- **Different last digits for the logistic regression, SVM or random forest:** other library versions. Use the versions in step 1. In particular, `src/data_prep/url_features.py` finds top-level domains with the list of domain endings that ships with tldextract, so another tldextract version can split some hosts differently.
- **`baseline (no best_params.json yet)` in the SVM's output:** `results/svm_tuning/best_params.json` is missing, so the SVM falls back to C=1.
- **Different CNN-LSTM numbers:** expected on another device (see [section 6](#6-cnn-lstm-sam-garcia)).
- **`ModuleNotFoundError: No module named 'src'`:** run the logistic regression from the top folder, as a module: `python -m src.meelod.logistic_regression`.
- **PowerShell refuses to run `Activate.ps1`:** run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that window, then activate again.
- **A changed feature extractor:** every model uses `src/data_prep/url_features.py` exactly as included in the zip. If you edited it, take it from the zip again.

## Detailed guides

Each model's own guide has more detail:
- [LOGISTIC_REGRESSION_REPRODUCTION.md](LOGISTIC_REGRESSION_REPRODUCTION.md): scoring a URL of your own. Its commands are for macOS and Linux.
- [SVM_REPRODUCTION.md](SVM_REPRODUCTION.md): using the saved model, and the machine and versions behind the results.
- [RANDOM_FOREST_REPRODUCTION.md](RANDOM_FOREST_REPRODUCTION.md): the output files.
- [CNN_LSTM_REPRODUCTION.md](CNN_LSTM_REPRODUCTION.md): device options and the output files.

The guides were written for a copy cloned from GitHub. You don't need git: skip their `git clone` and `cd ml_course_project_3` lines, and run the rest from the unzipped folder.

## Project layout

```
data/raw/                          downloaded CSVs (created by step 2)
data/clean/                        urls.csv and the train / val / test splits (created by step 2)
src/data_prep/data_prep.py         download, label unification, URL normalisation, deduplication
src/data_prep/make_splits.py       train / val / test split by host
src/data_prep/url_features.py      the 45 URL features (fitted on train), used by all four models
src/meelod/logistic_regression.py  logistic regression: validation thresholds, test results
src/meelod/check_labels.py         early check of the raw labels (not used by the models)
src/meelod/prepare_urls.py         early URL cleaning (not used by the models)
src/parsa/svm_model.py             linear SVM: train, calibrate and pick the threshold on val, score test
src/parsa/tune_svm.py              grouped cross-validation for the SVM, train split only
src/parsa/svm_figures.py           figures for the SVM (used by svm_model.py and tune_svm.py)
src/parsa/svm_error_analysis.py    error breakdowns behind the SVM discussion (reads the saved model)
src/random_forest_model.py         random forest: hyperparameter search on val, test results
src/sam/cnn_lstm_model.py          CNN-LSTM model (char, features, or both)
src/sam/tune_cnn_lstm.py           validation-only hyperparameter sweep for the CNN-LSTM
src/sam/evasion_benchmark.py       synthetic typosquatting and domain-spoofing stress test
results/svm/                       final SVM outputs: metrics.json, figures, error lists, feature weights,
                                   error_analysis.txt and the saved model, svm_model.joblib
results/svm_tuning/                cross-validation results for the SVM (cv_results.csv, best_params.json, cv_f1.png)
results/random_forest/             random_forest_best.csv (the best forest on val and test) and
                                   random_forest_hyperparameters.csv (every step of the search)
results/cnn_lstm/                  final tuned CNN-LSTM outputs (metrics.json, history.csv, model.pt, error lists, evasion.json)
results/cnn_lstm_char_baseline/    initial untuned character-only baseline run
results/cnn_lstm_tuning/           tuning.csv, tuning.log and best_config.json from the validation sweep
*_REPRODUCTION.md                  the four detailed guides
```

---

The sections below describe the data and the models in more detail.

## Data

| Source (`source` column) | Kaggle dataset | Rows | Original labels |
|---|---|---|---|
| `malicious_urls` | sid321axn/malicious-urls-dataset | 651,191 | benign, defacement, phishing, malware |
| `malicious_benign_urls` | siddharthkumar25/malicious-and-benign-urls | 450,176 | benign, malicious (plus a 0/1 `result` column) |

How the labels are unified:
- `malicious_urls`: benign maps to 0. Defacement, phishing and malware map to 1.
- `malicious_benign_urls`: the text label and the `result` column agree on every row (the script checks this and stops if they ever disagree), so `result` is the label.

### URL normalisation

In the raw data, some formatting follows the label rather than maliciousness:

| Raw URL has... | `malicious_urls` benign / malicious | `malicious_benign_urls` benign / malicious |
|---|---|---|
| a scheme (`http://`) | 8% / 68% | 100% / 100% |
| `https://` | 0.5% / 6% | 100% / 6% |
| a `www.` prefix | 3% / 48% | 99.8% / 13% |

A model trained on raw URLs would learn how each dataset was collected. `data_prep.py` therefore removes the scheme, a leading `www.` and any trailing `/`, and lowercases the host. The `url` column holds the normalised URL (use it for training). `url_raw` keeps the original.

### Deduplication

Duplicates are found after normalisation, so `http://www.a.com/` and `a.com` count as the same URL.

- **Conflicting labels:** 4,273 URLs are labelled benign in one row and malicious in another, and every copy of them is dropped. Most of these are in `malicious_urls`, which lists the same phishing URL twice: once with `http://` as phishing and once without a scheme as benign (for example a `DANSKEBANK-DK/FRAUD` page). This is label noise in the source data.
- **Corrupt rows:** 90 rows whose "URL" contains control characters or binary junk are removed.
- **Repeats within a source:** 26,215 rows removed.
- **In both sources:** 340,852 rows removed. 340,080 of the 345,738 benign URLs in `malicious_benign_urls` are benign URLs from `malicious_urls` with `https://www.` added. When a URL is in both, the `malicious_urls` row is kept, because its `orig_type` carries the attack type.

### Result

`data/clean/urls.csv` has 725,326 unique URLs (428,030 benign, 297,296 malicious) and these columns: `url`, `label`, `source`, `orig_type`, `url_raw`. `orig_type` keeps each dataset's own label so results can be broken down by attack type.

After deduplication, `malicious_benign_urls` contributes almost only malicious URLs (91,019 malicious, 5,635 benign). Do not use `source` as a feature. Expect per-source results to differ.

### Train / validation / test splits

`src/data_prep/make_splits.py` writes `data/clean/train.csv`, `val.csv` and `test.csv`. They have the same columns as `urls.csv`, plus `host`. **Every model in the project should use these files**, so that results can be compared.

| Split | Rows | Share | Malicious |
|---|---|---|---|
| train | 491,183 | 67.7% | 41.5% |
| val | 126,394 | 17.4% | 38.2% |
| test | 107,749 | 14.9% | 42.1% |

- The split is **by host**: every URL from a site (for example all `en.wikipedia.org` pages) is in the same split. 74% of URLs share a host with another URL, so a row-level split would let a model recognise sites it trained on and report scores that are too high.
- Hosts are assigned by a hash of the host name (70/15/15 of hosts), so the split is the same on every machine, and there is no seed to agree on. Row shares differ a little from 70/15/15 because hosts have different numbers of URLs.
- Tune on `val`. Use `test` only for final numbers.

## CNN-LSTM model

`src/sam/cnn_lstm_model.py` (PyTorch) reads `train.csv`, `val.csv` and `test.csv` and writes to `results/cnn_lstm/`. `--sample 5000` runs a quick smoke test and writes to `results/cnn_lstm_smoke/` (not included). It supports `--input char`, `--input features` (the 45 proposal features in `src/data_prep/url_features.py`), and `--input both` (both branches concatenated before the output layer).

- **Tuned configuration (`input=both`):** combines the character-level branch (normalised `url`, cut at 200 characters, embedding dim 64) and the 45-feature branch (20 numeric/ratio/indicator features + top-25 TLD one-hot fitted on `train`). Each branch runs Conv1D (128 filters, width 5) + max-pool → Conv1D (width 3) + max-pool → bidirectional LSTM (128) → max over time, followed by dropout (0.3) and a linear output layer (674,881 parameters).
- **Training & tuning:** AdamW, lr 1e-3, batch 512, at most 6 epochs, early stopping on validation F1 (patience 2), seed 42. Hyperparameters were selected on `val` via `src/sam/tune_cnn_lstm.py` (Stage 1 compared `char` 0.8193, `features` 0.7143, and `both` 0.8200 val F1; Stage 2 tuned kernel, hidden, channels, lr, dropout, max_len, and embed_dim, reaching 0.8276 val F1). The decision threshold is chosen on `val`, and `test` is used once for the final numbers.

### Results (test split, 107,749 URLs, threshold 0.49)

| Metric | Value |
|---|---|
| Accuracy | 0.8633 |
| Precision | 0.8530 |
| Recall | 0.8157 |
| F1 | 0.8340 |
| Failure rate | 0.1367 |
| False-positive rate | 0.1021 |
| Training time | 196 s (5 epochs, Apple GPU via MPS) |
| Prediction time | 3.4 s for the test set (about 31,300 URLs/s) |

Compared with the untuned character-only baseline (`results/cnn_lstm_char_baseline/`, accuracy 0.8600, F1 0.8340, FPR 0.1220), the tuned `both` model improves accuracy and precision (0.8530 vs 0.8326) and lowers the false-positive rate from 12.2% to 10.2%. Accuracy by original label on test: benign 0.90 (`malicious_urls`) and 0.78 (`malicious_benign_urls`), defacement 0.85, malware 0.82, phishing 0.69. Timings depend on the machine, and GPU training is not bit-for-bit repeatable, so expect small differences between runs.

`false_positives.csv` and `false_negatives.csv` hold the 200 most confident errors. Benign URLs flagged as malicious are mostly CMS-style paths such as `index.php?option=com_content&view=article&id=...`. Missed phishing and malware URLs are often ordinary-looking news and blog URLs (for example cbsnews.com article paths) whose labels are hard to predict from the text of the URL alone.

### Evasion stress test (`src/sam/evasion_benchmark.py`)

Synthetic perturbations on 3,000 test URLs per experiment (seed 2024, `results/cnn_lstm/evasion.json`):

- **Look-alikes of benign URLs** (correctly classified benign URLs perturbed): `typo` flagged 5.9% (+0.044 mean prob), `homoglyph` flagged 12.7% (+0.089), `spoof` (e.g. `secure.paypal.com.<host>`) flagged 31.3% (+0.244).
- **Disguised malicious URLs** (correctly detected malicious URLs perturbed, retention rate): `typo` 95.7% still detected, `homoglyph` 97.3%, `benign_padding` (`/wiki/Main_Page`) 97.2%, `brand_prefix` (`www.<brand>.com.<host>`) 92.6%.

## SVM model

`src/parsa/svm_model.py` (scikit-learn) reads `train.csv`, `val.csv` and `test.csv` and writes to `results/svm/`. It takes its settings from `results/svm_tuning/best_params.json`, which is included, so the cross-validation does not have to be run first. `--sample 5000` runs a quick smoke test and writes to `results/svm_smoke/` (not included). The saved model, `results/svm/svm_model.joblib` (2.4 KB), is included, like the CNN-LSTM's `model.pt`. It holds the fitted feature extractor, the calibrated SVM and the threshold, and `src/parsa/svm_error_analysis.py` reads it. It is a pickle of scikit-learn objects, so load it with scikit-learn 1.9.1; `svm_model.py` rebuilds it. To reproduce the results, or to score your own URLs with the saved model, follow [SVM_REPRODUCTION.md](SVM_REPRODUCTION.md).

- **Features:** the proposal's 45 URL features, computed by `src/data_prep/url_features.py`, the same extractor the CNN-LSTM uses, unchanged. There are 20 measurements of the normalised `url`: 5 lengths, 3 counts, the digit and special-character ratios of the domain, subdomains, path and query, and 4 indicators. The other 25 columns one-hot encode the 25 most common top-level domains in `train`. The lengths and counts are log-transformed (log1p), and every column is standardised with the mean and standard deviation of `train`, so each SVM weight is the change in score per standard deviation. `has_http` and `has_https` are 1 for only 96 training URLs, all malicious, and for no `val` or `test` URL, because `data_prep.py` removes the scheme. They are kept so that the SVM uses exactly the proposal's 45 features.
- **Model:** `LinearSVC` (liblinear) with C=0.001, squared hinge loss and balanced class weights, seed 42. It converges in 5 iterations.
- **Tuning:** `src/parsa/tune_svm.py` runs 3-fold cross-validation on `train` only. The folds are grouped by host (`StratifiedGroupKFold`), like the splits, and the feature extractor is refitted inside each fold. The rule was fixed before the run:
  - The highest mean F1 at each fold's best threshold wins.
  - Settings within 0.001 tie, and a tie goes to the smaller C, then to squared hinge.
  - A setting that does not converge in 5,000 iterations in every fold is not picked.
  - Balanced class weights stay unless dropping them gains more than 0.001.
- **Calibration and threshold:** Platt scaling, fitted on `val` with the trained SVM frozen, turns SVM scores into probabilities. The threshold is chosen on `val` with the CNN-LSTM's rule (best F1 from 0.05 to 0.95): 0.42, which is an SVM score of 0.037. `test` is scored once, for the final numbers.

Cross-validation, mean F1 at each fold's best threshold (`results/svm_tuning/cv_results.csv`, `cv_f1.png`):

| Loss | C=0.001 | C=0.01 | C=0.1 | C=1 | C=10 |
|---|---|---|---|---|---|
| squared hinge | **0.6595** | 0.6597 | 0.6597 | 0.6597 | 0.6597 |
| hinge | 0.6513 | 0.6505 † | 0.6470 † | 0.6399 † | 0.6431 † |

† Did not converge in 5,000 iterations in every fold, so not eligible. With squared hinge, all five values of C are within 0.0002 of each other, so the rule picks the smallest. Without class weights, squared hinge at C=0.001 scored 0.6576, so the balanced weights stay. For the chosen setting, the standard deviation of F1 across the folds is 0.0088.

### Results (test split, 107,749 URLs, threshold 0.42)

| Metric | SVM | CNN-LSTM (above) |
|---|---|---|
| Accuracy | 0.7447 | 0.8633 |
| Precision | 0.7542 | 0.8530 |
| Recall | 0.5835 | 0.8157 |
| F1 | 0.6580 | 0.8340 |
| Failure rate | 0.2553 | 0.1367 |
| False-positive rate | 0.1381 | 0.1021 |
| Training time | 14.5 s on a CPU (9.7 s feature extraction, 4.8 s SVM) | 196 s on an Apple GPU |
| Prediction time for the test set | 0.02 s (0.70 s with feature extraction, about 153,000 URLs/s) | 3.4 s |

| Original label | Test URLs | SVM accuracy | CNN-LSTM accuracy |
|---|---|---|---|
| benign (`malicious_urls`) | 61,584 | 0.8647 | 0.8994 |
| benign (`malicious_benign_urls`) | 823 | 0.6476 | 0.7849 |
| defacement | 15,111 | 0.8040 | 0.8459 |
| malware | 3,578 | 0.7521 | 0.8153 |
| phishing | 12,971 | 0.3532 | 0.6916 |
| malicious (`malicious_benign_urls`) | 13,682 | 0.5143 | 0.9002 |

The CNN-LSTM is ahead on every metric and on every original label. It reads the characters of the URL as well as the same 45 features. Its tuning runs (stage 1 in `results/cnn_lstm_tuning/tuning.csv`) split the gap on `val` into two parts of about the same size:
- With the 45 features alone, the CNN-LSTM reached F1 0.7143, against the SVM's 0.6071, so a non-linear model gets more from the same features.
- Adding the characters raised it to 0.8200. This part is what the 45 features leave out, such as words and file names.

On test, the SVM's ROC-AUC is 0.7934, its PR-AUC 0.7569 and its Brier score 0.181. Its test F1 is in line with cross-validation (0.6595). `val` is harder for it (F1 0.6071, ROC-AUC 0.7369), partly because it catches none of the 2,635 malware URLs from apbfiber.com, pastebin.com and toulousa.com, about half of the malware in `val`. Without these three hosts, `val` F1 would be 0.627 and ROC-AUC 0.760. Two full runs gave identical scores; only the timings changed.

**Hardware and versions.** Windows 11, Intel Core Ultra 7 265F (20 logical CPUs), 32 GB RAM, no GPU used; Python 3.11.9, scikit-learn 1.9.1, numpy 2.4.6, scipy 1.17.1, pandas 3.1.1, matplotlib 3.11.2, joblib 1.6.0, tldextract 5.4.0. liblinear runs on one CPU core. `svm_model.py` takes under 30 seconds and peaks at about 2.4 GB of memory. `svm_error_analysis.py` takes about 5 seconds. The cross-validation took 87 minutes, 85 of them for the hinge loss, which needed 910 to 5,000 iterations per fit, against 5 to 7 for the squared hinge loss. Timings depend on the machine.

**Outputs in `results/svm/`:**
- `metrics.json`: settings, Platt parameters, threshold, `val` and `test` metrics, accuracy by original label, timings and library versions.
- `test_summary.png`: confusion matrix, ROC and precision-recall curves, the report's figure (the panels are also saved as `confusion_matrix.png` and `roc_pr_curves.png`). `calibration.png`: predicted probability against the observed share of malicious URLs.
- `feature_weights.csv` and `feature_weights.png`: the weight of each of the 45 features, with its mean in benign and in malicious training URLs.
- `false_positives.csv` and `false_negatives.csv`: the 200 most confident errors of each kind.
- `error_breakdown.csv`: accuracy, false-positive rate and miss rate by original label, URL length, URL shape and whether the host is an IP address.
- `error_analysis.txt`, from `src/parsa/svm_error_analysis.py`: errors by host, URL patterns, doubtful labels, and explanations of single URLs' scores (each feature's standardised value times its weight). The error counts in the report come from it.
- `svm_model.joblib`: the saved model. [SVM_REPRODUCTION.md](SVM_REPRODUCTION.md#using-the-saved-model) shows how to load it and score URLs.

**What it learned.** The features are standardised, so the weights can be compared (`feature_weights.png`). The number of query parameters pushes most towards malicious (+0.47 per standard deviation), followed by the number of path segments (+0.20). `.com` pushes most towards benign (−0.38): 73.5% of benign training URLs are on .com, against 41.0% of malicious ones. This column alone adds −0.31 to the score of a .com URL and +0.47 to every other URL.

Correlated features share the evidence. A weight is the effect of its feature with the other 44 held fixed, so its sign can differ from what the class means suggest. For example, malicious training URLs have longer queries (17.5 against 7.8 characters on average), but query length pushes towards benign once the number of parameters is counted. Two of the proposal's indicators get small or negative weights:
- "Host is an IP address" (−0.01): the digits and dots of an IP address already give these URLs a high score, and all 2,447 malicious IP-address test URLs are caught.
- "Several top-level-domain names in host" (−0.08) is meant to catch hosts such as `paypal.com.evil.ru`. In practice, 23,761 of its 30,960 training URLs are ordinary hosts under `.com.br`, `.co.uk` or `.com.au`. Only 22% of the other 7,199 are labelled malicious; they include country subdomains such as `ca.linkedin.com` and phishing hosts labelled benign (see "Known label noise").

**Where it fails.** The features describe the shape of a URL, not its words:
- **Phishing** is the hardest attack type: 64.7% of phishing test URLs are missed. In these features they look like benign URLs. They are short (18 path characters on average, against 33 for benign URLs), mostly on .com (58%), often a bare domain (27%), and rarely have a query (8%).
- **File names** are invisible to it. It misses 57.6% of the 899 malicious test URLs that name an executable or archive (`.exe`, `.zip`, `.apk`, ...), including all 253 spdtextile.com malware URLs (such as `spdtextile.com/sclas/814Cl1.exe`). Malware on file-sharing sites looks like the other files there: it misses 317 onedrive.live.com and 158 drive.google.com URLs.
- **Benign sites with many query parameters or off .com** get flagged: 318 of the 352 allegro.pl test URLs (3.7% of all false positives), 135 of the 136 syosetu.com URLs and all 139 census-online.us URLs. Without allegro.pl, the false-positive rate would be 0.134.
- **Joomla URLs** (`index.php?option=com_...`) all have a query string. The SVM catches 96% of the 4,626 malicious ones and flags 98% of the 62 benign ones.
- **Domain-only URLs** are hard both ways: 28.9% of the benign ones are flagged and 37.6% of the malicious ones missed.

## Known label noise

`src/parsa/svm_error_analysis.py` found wrong labels in both directions. They affect every model trained and tested on these splits.

- **Phishing labelled benign.** PayPal phishing kits copy `webscr`, the path of PayPal's payment pages. Of the 4,480 training URLs that contain `webscr`, none of them on paypal.com, 93% are labelled benign (94% in `val`, 95.5% in `test`). URLs naming PayPal or battle.net on other hosts follow the same pattern, and 2,156 benign test URLs (3.5%) are of this kind.
  - The 45-feature SVM cannot see these words, and it flags 56% of the 929 benign-labelled `webscr` test URLs. If they are phishing, as their paths suggest, the noise counts these detections as false positives.
  - All 100 cafm.mn test URLs are labelled benign and flagged, and 99 of them are `webscr.htm` pages such as `cafm.mn/french/wp-content/uploads/2012/09/french/webscr.htm?...cmd=SignIn...`.
  - The SVM's most confident false positive is one of 16 test URLs on 2lo.rz.pl, all labelled benign. They look like a phishing kit's sign-in pages (`.../us/visa/index.html?cmd=SignIn&co_partnerId=2...`).
  - In `train`, some hosts that put a brand's domain in front of another are labelled benign too, such as all 98 URLs on `paypal.com.us.webscrlcmdl.login.submit.dispatch....digicozum.com`.
- **News articles labelled phishing.** 318 of the 325 news.cnet.com test URLs and 192 of the 213 wired.com test URLs are labelled phishing. The SVM misses all of them.

Because `test` has the same noise, a model that learns it scores higher on test. The labels were left as they are, so that every model is compared on the same data, and the report lists the noise as a limitation.

## Libraries

The data preparation and the models use pandas and numpy, scikit-learn (`LogisticRegression`, `LinearSVC` with Platt calibration and grouped cross-validation, `RandomForestClassifier`, and the metrics), PyTorch (the CNN-LSTM), tldextract (through `src/data_prep/url_features.py`, to split a host into subdomain, domain and top-level domain), matplotlib (the SVM's figures), joblib (saving the SVM and the random forest) and kagglehub (downloading the datasets). The versions are in [step 1](#1-set-up), and the references are in the report.

## AI Use

AI was used to help generate parts of markdown files along with some syntax review.
