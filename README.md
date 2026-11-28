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
python src/svm_model.py     # train and evaluate the SVM (not written yet)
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

`data/clean/urls.csv` has 1,101,367 rows and these columns: `url`, `label`, `source`, `orig_type`. `orig_type` keeps each dataset's own label so results can be broken down by attack type. In total, 773,841 rows are benign and 327,526 are malicious.

Data quality notes (printed each time `data_prep.py` runs):
- 10,072 URLs appear more than once within the same source, and 1,074 URLs appear in both sources. No URL has conflicting labels. Duplicates are kept for now. Remove them before the train/test split so the same URL does not end up on both sides.
- In `malicious_benign_urls`, every URL starts with a scheme (`http://` and so on). In `malicious_urls`, 8% of benign URLs have one, against 68% of malicious URLs. A model could pick up this formatting difference instead of real signs of maliciousness. Features that depend on the scheme should be handled with care, or the scheme should be stripped.

## Layout

```
data/raw/        downloaded CSVs (not committed)
data/clean/      urls.csv, the merged dataset (not committed)
src/data_prep.py download, label unification, merge
src/svm_model.py SVM model
results/svm/     SVM outputs
```
