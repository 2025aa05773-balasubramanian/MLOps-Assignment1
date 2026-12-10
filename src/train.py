import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, RocCurveDisplay, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.data import clean, FEATURES, NUMERIC, CATEGORICAL

def preprocessing():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])

def main():
    import mlflow
    out = Path("artifacts"); out.mkdir(exist_ok=True)
    df = clean(); X = df[FEATURES]; y = df.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {"logistic_regression": (LogisticRegression(max_iter=2000, random_state=42), {"model__C": [0.1, 1, 10]}), "random_forest": (RandomForestClassifier(random_state=42, n_jobs=1), {"model__n_estimators": [100, 200], "model__max_depth": [3, None]})}
    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri()); mlflow.set_experiment("heart-disease")
    searches = {}; summary = {}
    for name, (estimator, grid) in candidates.items():
        with mlflow.start_run(run_name=name):
            search = GridSearchCV(Pipeline([("prep", preprocessing()), ("model", estimator)]), grid, scoring={"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}, refit="roc_auc", cv=cv, n_jobs=1, error_score="raise", return_train_score=True)
            search.fit(Xtr, ytr); searches[name] = search
            mlflow.log_params({"model": name, "cv_folds": 5, "seed": 42, **search.best_params_})
            cv_metrics = {"cv_" + metric: float(search.cv_results_["mean_test_" + metric][search.best_index_]) for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]}
            mlflow.log_metrics(cv_metrics)
            fig, ax = plt.subplots(figsize=(6, 4)); ax.bar(cv_metrics.keys(), cv_metrics.values()); ax.set_ylim(0, 1); ax.set_ylabel("Mean cross-validation score"); fig.autofmt_xdate(); fig.tight_layout()
            cv_plot = out / (name + "_cv_metrics.png"); fig.savefig(cv_plot, dpi=160); plt.close(fig); mlflow.log_artifact(str(cv_plot))
            results = __import__("pandas").DataFrame(search.cv_results_); path = out / (name + "_cv.csv"); results.to_csv(path, index=False); mlflow.log_artifact(str(path))
            # Out-of-fold plots use the selected hyperparameters on the same folds used
            # for tuning; they are descriptive, not an unbiased performance estimate.
            oof_prob = cross_val_predict(search.best_estimator_, Xtr, ytr, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
            oof_pred = (oof_prob >= 0.5).astype(int)
            for display, suffix in [(RocCurveDisplay.from_predictions(ytr, oof_prob), "cv_roc.png"), (ConfusionMatrixDisplay.from_predictions(ytr, oof_pred), "cv_confusion_matrix.png")]:
                display.figure_.tight_layout(); plot_path = out / (name + "_" + suffix); display.figure_.savefig(plot_path, dpi=160); plt.close(display.figure_); mlflow.log_artifact(str(plot_path))
            model_path = out / (name + "_model.joblib"); joblib.dump(search.best_estimator_, model_path); mlflow.log_artifact(str(model_path))
            summary[name] = {"cv_roc_auc": float(search.best_score_), "cv_metrics": cv_metrics, "best_params": search.best_params_}
    winner = max(searches, key=lambda n: searches[n].best_score_); model = searches[winner].best_estimator_
    pred = model.predict(Xte); prob = model.predict_proba(Xte)[:, 1]
    metrics = {"accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred, zero_division=0), "recall": recall_score(yte, pred), "f1": f1_score(yte, pred, zero_division=0), "roc_auc": roc_auc_score(yte, prob)}
    with mlflow.start_run(run_name="selected_" + winner):
        mlflow.log_params({"selected_model": winner, "selection_metric": "training_cv_roc_auc", **searches[winner].best_params_}); mlflow.log_metrics(metrics)
        for display, filename in [(RocCurveDisplay.from_predictions(yte, prob), "roc.png"), (ConfusionMatrixDisplay.from_predictions(yte, pred), "confusion_matrix.png")]:
            display.figure_.tight_layout(); display.figure_.savefig(out / filename, dpi=160); plt.close(display.figure_); mlflow.log_artifact(str(out / filename))
        joblib.dump(model, out / "model.joblib"); mlflow.log_artifact(str(out / "model.joblib"))
        for f in Path("artifacts/eda").glob("*"): mlflow.log_artifact(str(f), "eda")
    summary["selected"] = winner; summary["test_metrics"] = metrics; summary["train_rows"] = len(Xtr); summary["test_rows"] = len(Xte)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))
if __name__ == "__main__": main()
