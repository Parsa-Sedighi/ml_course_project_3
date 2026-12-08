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
python src/data_prep.py     # download both datasets, write data/clean/urls.csv
python src/make_splits.py   # split urls.csv into train.csv / val.csv / test.csv
python src/svm_model.py     # train and evaluate the SVM (not written yet)
python src/cnn_lstm_model.py  # train and evaluate the CNN-LSTM (about 3 minutes on an Apple GPU)
```

`data_prep.py` copies the raw CSVs into `data/raw/`. If they are already there, run `python src/data_prep.py --no-download` to work offline.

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

`src/make_splits.py` writes `data/clean/train.csv`, `val.csv` and `test.csv`. They have the same columns as `urls.csv`, plus `host`. **Every model in the project should use these files**, so that results can be compared.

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
src/data_prep.py download, label unification, merge
src/make_splits.py train / val / test split by host
src/svm_model.py SVM model
src/cnn_lstm_model.py character-level CNN-LSTM model
results/svm/     SVM outputs
results/cnn_lstm/ CNN-LSTM outputs (metrics.json, history.csv, model.pt, error lists)
```

## CNN-LSTM model

`src/cnn_lstm_model.py` (PyTorch) reads `train.csv`, `val.csv` and `test.csv` and writes to `results/cnn_lstm/`. `--sample 5000` runs a quick smoke test and writes to `results/cnn_lstm_smoke/` (not committed).

- **Input:** the normalised `url`, one id per character (letters, digits and URL punctuation; anything else is one "unknown" id), cut at 200 characters (1.8% of training URLs are longer) and padded.
- **Layers:** embedding (32) → Conv1D (128 filters, width 5) + max-pool → Conv1D (width 3) + max-pool → bidirectional LSTM (128) → max over time → dropout → linear. 337,121 parameters.
- **Training:** AdamW, lr 2e-3, batch 512, at most 6 epochs, early stopping on validation F1 (patience 2), seed 42. The decision threshold is chosen on `val`. `test` is used once for the final numbers.

### Results (test split, 107,749 URLs, threshold 0.48)

| Metric | Value |
|---|---|
| Accuracy | 0.8600 |
| Precision | 0.8326 |
| Recall | 0.8354 |
| F1 | 0.8340 |
| Failure rate | 0.1400 |
| False-positive rate | 0.1220 |
| Training time | 149 s (5 epochs, Apple GPU via MPS) |
| Prediction time | 2.6 s for the test set (about 41,800 URLs/s) |

At the default threshold of 0.5 the results are almost the same (F1 0.8333, false-positive rate 0.1154). Accuracy by original label on test: benign 0.88 (`malicious_urls`) and 0.76 (`malicious_benign_urls`), defacement 0.87, malware 0.82, phishing 0.72. Timings depend on the machine, and GPU training is not bit-for-bit repeatable, so expect small differences between runs.

`false_positives.csv` and `false_negatives.csv` hold the 200 most confident errors. Benign URLs flagged as malicious are mostly CMS-style paths such as `index.php?option=com_content&view=article&id=...`. Missed phishing and malware URLs are often ordinary-looking news and blog URLs (for example cbsnews.com article paths) whose labels are hard to predict from the text of the URL alone.
