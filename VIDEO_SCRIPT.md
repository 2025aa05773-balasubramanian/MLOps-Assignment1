# Heart Disease MLOps — Video Script

**Suggested duration:** 3–5 minutes  
**Presenter:** [Your name]  
**Student ID:** [Your student ID]

Record your screen as you walk through the steps below. Replace the placeholders with your details. Describe only results that are actually visible during your recording.

## 1. Introduction and project structure — 30 seconds

Show the `heart-mlops` project folder. Point out `src`, `data`, `tests`, `Dockerfile`, `.github/workflows`, and `k8s`.

> Hello, I’m [your name]. This is my MLOps assignment on predicting heart disease using the UCI Heart Disease dataset. I’ll demonstrate the data analysis, model training, experiment tracking, Docker container, and Kubernetes deployment.

## 2. Dataset and exploratory analysis — 30 seconds

Show the visualizations in `artifacts/eda/`: histograms, correlation heatmap, class balance, and feature relationships. Show the missing-value summary if time permits.

> The dataset contains 303 records with 13 predictors and a diagnosis target. I converted diagnosis grades into a binary outcome. The analysis includes class distribution, histograms, a correlation heatmap, missing values, and feature relationships. Missing values are handled inside the training pipeline.

## 3. Models and results — 40 seconds

Show `artifacts/metrics.json`, `artifacts/roc.png`, and `artifacts/confusion_matrix.png`.

> I trained Logistic Regression and Random Forest, tuned their parameters using five-fold stratified cross-validation, and selected the model using cross-validation ROC-AUC. Logistic Regression was selected. On the 61-record test set, it achieved approximately 88.5 percent accuracy, 88.1 percent F1-score, and 0.966 ROC-AUC.

## 4. MLflow — 30 seconds

From the project directory, run:

```bash
source .venv/bin/activate
mlflow ui --backend-store-uri ./mlruns --port 5000
```

Open the MLflow UI yourself and show the experiment runs, parameters, metrics, and artifacts.

> MLflow records the model parameters, evaluation metrics, plots, and saved model artifacts so the experiments can be compared and reproduced.

## 5. Tests and Docker — 45 seconds

In another terminal, from the project directory, run:

```bash
.venv/bin/ruff check --select F src tests
.venv/bin/python -m pytest -q
sg docker -c 'docker images heart-api:local'
sg docker -c 'docker ps'
```

Show `artifacts/docker-smoke-test.json` as the recorded result.

> The lint and unit tests pass. The Docker image packages the API, the trained model, and its inference dependencies. I tested the container’s health, prediction, and metrics endpoints.

## 6. Kubernetes and monitoring — 45 seconds

From the project directory, run:

```bash
export KUBECONFIG="$PWD/.tools/heart-assignment.kubeconfig"
.tools/kubectl get nodes,pods,service
```

Show `artifacts/kubernetes-smoke-test.json` and `artifacts/kubernetes-metrics-check.txt`.

> The API is deployed to a local k3d Kubernetes cluster. The deployment has two replicas, and the LoadBalancer service exposes the application inside the local cluster. I sent a sample prediction through the service and confirmed that the Prometheus metrics are available.

If the cluster is stopped, start it first:

```bash
sg docker -c '.tools/k3d cluster start heart-assignment'
```

## 7. CI/CD and closing — 30 seconds

Show `.github/workflows/ci.yml`. If you have pushed the repository and run the workflow, show the actual GitHub Actions run.

> The GitHub Actions workflow is configured to run linting, tests, model training, and a Docker build and smoke test. The workflow fails if a required check fails. This project is an educational demonstration and is not validated for clinical use. Thank you.

Only say that the workflow ran successfully if you can show an actual successful run.
