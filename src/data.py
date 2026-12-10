from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = [x for x in FEATURES if x not in NUMERIC]

def download(path="data/processed.cleveland.data"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(URL, path)

def clean(path="data/processed.cleveland.data"):
    df = pd.read_csv(path, names=FEATURES + ["target"], na_values="?")
    df = df.apply(pd.to_numeric, errors="raise")
    if df.target.isna().any() or not df.target.isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Invalid target")
    df["target"] = (df.target > 0).astype(int)
    return df

if __name__ == "__main__":
    download()
    clean().to_csv("data/heart_clean.csv", index=False)
