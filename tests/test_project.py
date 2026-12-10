import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from src.data import clean, FEATURES
from src.train import preprocessing
from src.api import app

def test_clean_binary_and_missing(tmp_path):
    row = [63,1,3,145,233,1,0,150,0,2.3,3,"?",6,2]
    path = tmp_path / "data.csv"; path.write_text(",".join(map(str, row)) + "\n")
    df = clean(path); assert df.target.iloc[0] == 1 and pd.isna(df.ca.iloc[0])

def test_preprocessing_handles_missing_and_unknown():
    a = pd.DataFrame([[63,1,3,145,233,1,0,150,0,2.3,3,np.nan,6], [50,0,2,120,200,0,1,160,0,1.,2,0,3]], columns=FEATURES)
    prep = preprocessing().fit(a); b = a.copy(); b.loc[0, "cp"] = 99
    assert np.isfinite(prep.transform(b).toarray() if hasattr(prep.transform(b), "toarray") else prep.transform(b)).all()

def test_api_validation_and_prediction():
    class Model:
        def predict_proba(self, x): return np.array([[.2, .8]])
    payload = dict(zip(FEATURES, [63,1,3,145,233,1,0,150,0,2.3,3,0,6]))
    with TestClient(app) as c:
        app.state.model = Model()
        assert c.get("/health").status_code == 200
        result = c.post("/predict", json=payload)
        assert result.status_code == 200 and result.json()["prediction"] == 1
        assert c.post("/predict", json={**payload, "age": -1}).status_code == 422
        assert "heart_prediction_requests_total" in c.get("/metrics").text
