# ml_course_project_3: Malicious URL detection

We classify URLs as benign (0) or malicious (1) using two public Kaggle datasets.

## Setup

Python 3.11 or later.

```
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

`kagglehub` downloads public datasets without logging in. If a download is refused, set up a Kaggle API token as described in the kagglehub docs.

## Running

```
python src/data_prep/data_prep.py     # download both datasets, write data/clean/urls.csv
python src/data_prep/make_splits.py   # split urls.csv into train.csv / val.csv / test.csv
python src/parsa/svm_model.py     # SVM on the 45 URL features: train, calibrate and pick the threshold on val, score test (under a minute on a CPU)
python src/parsa/svm_error_analysis.py  # optional: the error breakdowns quoted in the report, from the saved model (under a minute)
python src/parsa/tune_svm.py      # optional: grouped cross-validation for the SVM (about 90 minutes; its results are committed)
python src/sam/cnn_lstm_model.py  # train and evaluate the tuned CNN-LSTM (about 3.5 minutes on an Apple GPU)
python src/sam/tune_cnn_lstm.py   # optional: re-run the validation hyperparameter sweep
python src/sam/evasion_benchmark.py  # run the synthetic typosquatting/spoofing stress test on results/cnn_lstm
```

`data_prep.py` copies the raw CSVs into `data/raw/`. If they are already there, run `python src/data_prep/data_prep.py --no-download` to work offline.

Step-by-step instructions, with the output to expect: [SVM_REPRODUCTION.md](SVM_REPRODUCTION.md) for the SVM and [CNN_LSTM_REPRODUCTION.md](CNN_LSTM_REPRODUCTION.md) for the CNN-LSTM.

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

## Layout

```
data/raw/        downloaded CSVs (not committed)
data/clean/      urls.csv, the merged dataset (not committed)
src/data_prep/data_prep.py download, label unification, merge
src/data_prep/make_splits.py train / val / test split by host
src/data_prep/url_features.py 45 URL features from the proposal (fit on train, used by the CNN-LSTM and the SVM)
src/parsa/svm_model.py linear SVM on the 45 URL features: train, calibrate and pick the threshold on val, score test
src/parsa/tune_svm.py  grouped cross-validation for the SVM, train split only
src/parsa/svm_figures.py figures for the SVM (used by svm_model.py and tune_svm.py)
src/parsa/svm_error_analysis.py error breakdowns behind the SVM discussion (reads the saved model)
src/sam/cnn_lstm_model.py CNN-LSTM model (char, features, or both)
src/sam/tune_cnn_lstm.py validation-only hyperparameter sweep for CNN-LSTM
src/sam/evasion_benchmark.py synthetic typosquatting and domain-spoofing stress test
results/svm/     final SVM outputs: metrics.json, figures, error lists, feature weights, error_analysis.txt
                 and the saved model, svm_model.joblib
results/svm_tuning/ cross-validation results for the SVM (cv_results.csv, best_params.json, cv_f1.png)
results/cnn_lstm/ final tuned CNN-LSTM outputs (metrics.json, history.csv, model.pt, error lists, evasion.json)
results/cnn_lstm_char_baseline/ initial untuned character-only baseline run
results/cnn_lstm_tuning/ tuning.csv and best_config.json from the validation sweep
report/          LaTeX sections for data preparation and the SVM, and their BibTeX references
SVM_REPRODUCTION.md step-by-step instructions to reproduce the SVM results
CNN_LSTM_REPRODUCTION.md step-by-step instructions to reproduce the CNN-LSTM results
```

## CNN-LSTM model

`src/cnn_lstm_model.py` (PyTorch) reads `train.csv`, `val.csv` and `test.csv` and writes to `results/cnn_lstm/`. `--sample 5000` runs a quick smoke test and writes to `results/cnn_lstm_smoke/` (not committed). It supports `--input char`, `--input features` (the 45 proposal features in `src/url_features.py`), and `--input both` (both branches concatenated before the output layer).

- **Tuned configuration (`input=both`):** combines the character-level branch (normalised `url`, cut at 200 characters, embedding dim 64) and the 45-feature branch (20 numeric/ratio/indicator features + top-25 TLD one-hot fitted on `train`). Each branch runs Conv1D (128 filters, width 5) + max-pool → Conv1D (width 3) + max-pool → bidirectional LSTM (128) → max over time, followed by dropout (0.3) and a linear output layer (674,881 parameters).
- **Training & tuning:** AdamW, lr 1e-3, batch 512, at most 6 epochs, early stopping on validation F1 (patience 2), seed 42. Hyperparameters were selected on `val` via `src/tune_cnn_lstm.py` (Stage 1 compared `char` 0.8193, `features` 0.7143, and `both` 0.8200 val F1; Stage 2 tuned kernel, hidden, channels, lr, dropout, max_len, and embed_dim, reaching 0.8276 val F1). The decision threshold is chosen on `val`, and `test` is used once for the final numbers.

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

### Evasion stress test (`src/evasion_benchmark.py`)

Synthetic perturbations on 3,000 test URLs per experiment (seed 2024, `results/cnn_lstm/evasion.json`):

- **Look-alikes of benign URLs** (correctly classified benign URLs perturbed): `typo` flagged 5.9% (+0.044 mean prob), `homoglyph` flagged 12.7% (+0.089), `spoof` (e.g. `secure.paypal.com.<host>`) flagged 31.3% (+0.244).
- **Disguised malicious URLs** (correctly detected malicious URLs perturbed, retention rate): `typo` 95.7% still detected, `homoglyph` 97.3%, `benign_padding` (`/wiki/Main_Page`) 97.2%, `brand_prefix` (`www.<brand>.com.<host>`) 92.6%.

## SVM model

`src/parsa/svm_model.py` (scikit-learn) reads `train.csv`, `val.csv` and `test.csv` and writes to `results/svm/`. It takes its settings from `results/svm_tuning/best_params.json`, which is committed, so the cross-validation does not have to be run first. `--sample 5000` runs a quick smoke test and writes to `results/svm_smoke/` (not committed). The saved model, `results/svm/svm_model.joblib` (2.4 KB), is committed, like the CNN-LSTM's `model.pt`. It holds the fitted feature extractor, the calibrated SVM and the threshold, and `src/parsa/svm_error_analysis.py` reads it. It is a pickle of scikit-learn objects, so load it with scikit-learn 1.9.1; `svm_model.py` rebuilds it. To reproduce the results, or to score your own URLs with the saved model, follow [SVM_REPRODUCTION.md](SVM_REPRODUCTION.md).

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

## Libraries and generative AI

**Libraries.** The data preparation and the SVM use pandas, numpy, scikit-learn (`LinearSVC`, Platt calibration, grouped cross-validation, metrics), tldextract (through `src/data_prep/url_features.py`, to split a host into subdomain, domain and top-level domain), matplotlib (figures), joblib (saving the model) and kagglehub (downloading the datasets). The versions used for the SVM are under "Hardware and versions" above, and the references are in `report/svm_references.bib`. The CNN-LSTM also uses PyTorch.

**Generative AI.** Data preparation and the SVM (Parsa Sedighi): Parsa used Claude Code, Anthropic's AI coding assistant, with the Claude Opus 5.5 model. At Parsa's request, it drafted the plan for the SVM, wrote and ran most of the code, analysed the outputs, and drafted the README sections, journal entries and report sections for this work. Parsa directed the work, chose between the options it proposed, ran some of the scripts, and reviewed the results and the text. Every number comes from the scripts in this repository.
