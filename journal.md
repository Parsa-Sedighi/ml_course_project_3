# Project journal

## 2026-11-27: Project setup and data preparation

### Repo layout
- Created `data/raw/`, `data/clean/`, `src/`, `results/svm/`, `README.md`, `requirements.txt` and `.gitignore`.
- The datasets are not committed. `src/data_prep.py` downloads them and rebuilds the clean file. The clean CSV is about 99 MB, which is close to GitHub's 100 MB file limit.
- `src/svm_model.py` is only a placeholder for now.
- Dependencies are kagglehub, pandas, numpy and scikit-learn, installed in a local `.venv`.

### Loading and unifying labels
Two Kaggle datasets were downloaded with kagglehub:

| Source | Kaggle dataset | Rows | Labels |
|---|---|---|---|
| `malicious_urls` | sid321axn/malicious-urls-dataset | 651,191 | benign 428,103 · defacement 96,457 · phishing 94,111 · malware 32,520 |
| `malicious_benign_urls` | siddharthkumar25/malicious-and-benign-urls | 450,176 | benign 345,738 · malicious 104,438 |

- `malicious_urls`: benign maps to 0. Defacement, phishing and malware map to 1.
- `malicious_benign_urls`: the text `label` and the 0/1 `result` column agree on all 450,176 rows. The script stops with an error if they ever disagree.
- Every row keeps a `source` column and the dataset's own label in `orig_type`, so results can be broken down by attack type later.

### Finding: URL formatting follows the label
Before any model was built, a check of the raw URLs showed formatting that depends on the label:

| Raw URL has... | `malicious_urls` benign / malicious | `malicious_benign_urls` benign / malicious |
|---|---|---|
| a scheme (`http://`) | 8% / 68% | 100% / 100% |
| `https://` | 0.5% / 6% | 100% / 6% |
| a `www.` prefix | 3% / 48% | 99.8% / 13% |
| a trailing `/` | 26% / 14% | 27% / 28% |

A model trained on raw URLs could separate the classes from formatting alone and learn nothing about maliciousness.

**Decision:** normalise every URL by removing the scheme, a leading `www.` and any trailing `/`, and by lowercasing the host. Training uses the normalised URL in the `url` column. The original is kept in `url_raw`.

**Trade-off:** `https` might carry some real signal, but in this data it mostly reflects how each dataset was collected, so it is removed.

### Finding: many duplicates, revealed by normalisation
Duplicates were looked for after normalisation, which matters because two URLs that differ only in their prefix are the same URL:

- **The two datasets overlap heavily.** 340,080 of the 345,738 benign URLs in `malicious_benign_urls` are benign URLs from `malicious_urls` with `https://www.` added. Without normalisation, only 1,074 URLs had looked shared.
- **Some URLs have both labels.** 4,273 URLs are labelled benign in one row and malicious in another. Most of them are in `malicious_urls`, which lists the same phishing URL once with `http://` as phishing and once without a scheme as benign (for example a `DANSKEBANK-DK/FRAUD` page). This is label noise in the source data.

**Decisions:**
- Drop every copy of a URL that has both labels, because the true label is not known.
- Within a source, keep the first copy of a repeated URL.
- When a URL is in both sources, keep the `malicious_urls` row, because its `orig_type` gives the attack type.

| Step | Rows removed |
|---|---|
| Corrupt (control characters or binary junk in the URL) | 90 |
| Labelled both ways (4,273 URLs) | 8,884 |
| Repeats within a source | 26,215 |
| Already in the other source | 340,852 |
| **Kept** | **725,326 of 1,101,367** |

### Clean dataset (`data/clean/urls.csv`)
725,326 unique URLs: 428,030 benign and 297,296 malicious.

| Source | orig_type | Label | Rows |
|---|---|---|---|
| malicious_urls | benign | 0 | 422,395 |
| malicious_urls | defacement | 1 | 95,308 |
| malicious_urls | phishing | 1 | 87,378 |
| malicious_urls | malware | 1 | 23,591 |
| malicious_benign_urls | benign | 0 | 5,635 |
| malicious_benign_urls | malicious | 1 | 91,019 |

### Open issues for modelling
- `malicious_benign_urls` is now about 94% malicious, so `source` is strongly linked to the label. Do not use it as a feature, and expect results broken down by source to differ.
- One difference remains in the clean data. In `malicious_benign_urls`, 10% of benign URLs have a path, against 92% of its malicious URLs. It affects only about 5.6k rows, so it was left as is.
- Next step: write `src/svm_model.py`, starting with the train/test split and the features.

## 2026-11-30: Verification and corrupt rows

The clean file was checked directly against the requirements: the datasets are combined, there are no duplicates, and every row is a URL with a consistent label.

- Combined: both sources are present (628,672 rows from `malicious_urls` and 96,654 from `malicious_benign_urls`).
- No duplicates: 0 repeated values in `url`.
- Consistent labels: `label` is always 0 (benign) or 1 (malicious), and it matches `orig_type` on every row.

**Bug found:** one row had an empty `url`. Its raw value was binary junk containing line breaks, which the host-splitting regex did not handle, so the cleaned URL came out as missing (NaN) instead of `""` and got past the empty-row filter. A search turned up 90 raw rows containing control characters, mostly "phishing" rows in `malicious_urls`, and several are not URLs at all.

**Fix:** rows with control characters are dropped as corrupt, and the regex now handles line breaks. The clean file now has 725,326 rows (428,030 benign and 297,296 malicious). The counts above were updated to match.

## 2026-11-30: Train / validation / test splits

Added `src/make_splits.py`, which writes `data/clean/train.csv`, `val.csv` and `test.csv`.

**Decision: split by host, not by row.** 74% of URLs share a host with at least one other URL (246,016 hosts for 725,326 URLs). The largest hosts are en.wikipedia.org (13,211 URLs), youtube.com (8,630) and facebook.com (7,779). With a row-level split, a model would see most sites during training and be tested on other pages from the same sites, which overstates how well it handles unseen sites.

**How:** each host goes to a split according to an MD5 hash of the host name (70% / 15% / 15% of hosts). This is deterministic, so everyone gets the same split without sharing a seed. It was checked that no host and no URL appears in more than one split.

| Split | Rows | Share | Malicious |
|---|---|---|---|
| train | 491,183 | 67.7% | 41.5% |
| val | 126,394 | 17.4% | 38.2% |
| test | 107,749 | 14.9% | 42.1% |

**Trade-off:** row shares and malicious rates differ slightly from an exact 70/15/15 split, because hosts are kept whole. Every attack type appears in every split (malware has the fewest test rows, at 3,578).

**Not measured yet:** how much a row-level split would actually inflate scores. A quick comparison with a baseline model would show whether grouping by host matters for this data.

## 2026-12-08: CNN-LSTM model (Sam Garcia)

Added `src/cnn_lstm_model.py`, which trains and evaluates the CNN-LSTM on the shared host-based splits. Results are in `results/cnn_lstm/` and the README.

**Decision: character-level input.** The model reads the normalised URL character by character instead of hand-made features. The convolutions pick up local patterns (odd subdomains, path tokens) and the LSTM relates them across the URL, as the proposal describes. It also gives the SVM (character n-grams) a like-for-like comparison.

**Decision: PyTorch.** Added `torch` to `requirements.txt`. The model has 337k parameters and trains in about 2.5 minutes on an Apple GPU.

**Result (test):** accuracy 0.860, precision 0.833, recall 0.835, F1 0.834, false-positive rate 0.122, trained in 149 s and predicts about 41,800 URLs/s. Validation F1 peaked at epoch 3 (0.814) and the model overfit afterwards, so early stopping kept epoch 3.

**Observations:**
- Scores are well below what a row-level split would probably give, because test hosts are never seen in training. The README already lists this comparison as not measured yet.
- Phishing is the weakest attack type (accuracy 0.72). Many phishing and malware rows are ordinary-looking news or blog URLs, which suggests label noise in the source data as well as model limits.
- Benign URLs with `index.php?option=com_...` paths are often flagged, because 98.8% of the 23,028 training URLs containing `index.php?option=com_` are malicious, so the model learns the pattern as a malicious signal.
- Only one seed and one architecture were run. Tuning (filter widths, hidden size, max length) is still to do.

## 2026-12-08 (later): 45 features, validation tuning, and evasion benchmark (Sam Garcia)

To match the proposal's mention of 45 URL features as well as the tuning and evasion-benchmark tasks:

- **45-feature extractor (`src/url_features.py`):** implemented the 20 numeric/ratio/indicator features plus top-25 TLD one-hot encoding (fitted on `train` only; `tldextract` added to `requirements.txt`). Updated `src/cnn_lstm_model.py` to support `--input char`, `--input features`, and `--input both`. Saved the earlier character-only run in `results/cnn_lstm_char_baseline/`.
- **Validation tuning (`src/tune_cnn_lstm.py`, `results/cnn_lstm_tuning/`):** Stage 1 compared input modes on `val` (`char`: 0.8193, `features`: 0.7143, `both`: 0.8200 F1). Stage 2 swept `kernel`, `hidden`, `channels`, `lr`, `dropout`, `max_len`, and `embed_dim` around `both`, improving `val` F1 to 0.8276 with `lr=0.001` and `embed_dim=64`.
- **Final tuned run (`results/cnn_lstm/`):** test accuracy 0.8633, precision 0.8530, recall 0.8157, F1 0.8340, FPR 0.1021 (down from 0.1220 in the char baseline), 196 s train, 3.4 s predict (~31,300 URLs/s).
- **Evasion stress test (`src/evasion_benchmark.py`, `results/cnn_lstm/evasion.json`):** on 3,000 test URLs per perturbation, benign look-alikes had 5.9% (`typo`), 12.7% (`homoglyph`), and 31.3% (`spoof`) flagged as malicious; detected malicious URLs retained 95.7% (`typo`), 97.3% (`homoglyph`), 97.2% (`benign_padding`), and 92.6% (`brand_prefix`) detection.

## 2026-12-11: Linear SVM on the 45 URL features (Parsa Sedighi)

Added the linear SVM in `src/parsa/`: `svm_model.py`, `tune_svm.py`, `svm_figures.py` and `svm_error_analysis.py`. Results are in `results/svm/` and `results/svm_tuning/`, the README describes them, and `SVM_REPRODUCTION.md` gives the steps to reproduce them.

**Decision: the proposal's 45 features, not character n-grams.** The proposal's abstract gives every model the same 45 URL features, but its SVM section planned TF-IDF character 1–5-grams. The SVM follows the abstract. It uses Sam's `src/data_prep/url_features.py` unchanged. An earlier SVM on character n-grams is kept on the branch `svm-ngrams` and is not part of these results. The final paper corrects the proposal's SVM section.

**Set-up:**
- `LinearSVC` (liblinear) with balanced class weights, seed 42. The extractor is fitted on `train` (the top 25 TLDs, and the mean and standard deviation of each column) and standardises every column.
- `has_http` and `has_https` are 1 for only 96 training URLs (89 and 7, all malicious) and for no `val` or `test` URL, because `data_prep.py` removes the scheme. After standardising, these URLs sit 265 and 74 standard deviations from the mean. The two features were kept so that the feature set is the proposal's. Their weights end up small (0.02 and 0.005), and since both features are 0 for every `val` and `test` URL, together they shift each of those URLs' SVM scores by less than 0.001.
- 3-fold cross-validation on `train`, grouped by host, with the extractor refitted inside each fold. The selection rule was written down before the run (see the README).

**Cross-validation (87 minutes):**
- With squared hinge loss, mean F1 is 0.6595 to 0.6597 for every C from 0.001 to 10, so the rule took the smallest, C=0.001.
- The hinge loss scored lower (0.6399 to 0.6513) and did not converge within 5,000 iterations for C ≥ 0.01. Those fits took 85 of the 87 minutes.
- Dropping the class weights gave 0.6576, so they stay.

**Result (test, threshold 0.42 chosen on `val`):** accuracy 0.7447, precision 0.7542, recall 0.5835, F1 0.6580, false-positive rate 0.1381, ROC-AUC 0.7934. Training takes 14.5 s on a CPU. Two full runs gave identical scores. The CNN-LSTM (F1 0.8340) is ahead on every metric and every original label.

**Observations:**
- On `val`, the gap to the CNN-LSTM splits into two parts of about the same size. With the 45 features alone, the CNN-LSTM reached F1 0.7143, against the SVM's 0.6071: that part is the non-linear model. Adding the characters raised it to 0.8200: that part is what the 45 features leave out, such as words and file names.
- Only 35% of phishing URLs are caught. In these features they look like benign URLs: short, mostly .com, often a bare domain.
- The largest weights are the number of query parameters (towards malicious) and `.com` (towards benign). Because the features are correlated, some weights have the opposite sign to the class means, for example query length, "host is an IP address" and "several top-level-domain names in host".
- `val` is harder than `test` (F1 0.6071). Part of the reason is that the SVM catches none of the 2,635 malware URLs on three `val` hosts (apbfiber.com, pastebin.com and toulousa.com). Without them, `val` F1 would be 0.627.
- The label noise shows in both directions. All 100 cafm.mn test URLs are labelled benign and flagged, and 99 of them are `webscr.htm` phishing-kit pages. The most confident false positive, on 2lo.rz.pl, also looks like a phishing kit's sign-in page. The SVM misses all 318 news.cnet.com articles labelled phishing.

**Not done:** the evasion benchmark was not run on the SVM. Only one split and one seed were used.
