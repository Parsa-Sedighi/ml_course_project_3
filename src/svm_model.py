from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "clean" / "urls.csv"
RESULTS_DIR = ROOT / "results" / "svm"


def main():
    raise NotImplementedError("SVM training is not written yet")


if __name__ == "__main__":
    main()
