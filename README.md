# Heart disease MLOps assignment

Repository: https://github.com/2025aa05773-balasubramanian/MLOps-Assignment1

An educational, end-to-end binary classification pipeline using the UCI Cleveland heart disease dataset. This is a teaching demonstration and is not validated for clinical use.

## Data and reproducibility

Janosi, Steinbrunn, Pfisterer and Detrano, *Heart Disease* (1989), [UCI repository](https://doi.org/10.24432/C52P4X), CC BY 4.0. The processed Cleveland subset contains 303 records, 13 predictors and one diagnosis field. Diagnosis 0 is absence; values 1–4 are presence. The original file is included; to download it again and regenerate the cleaned CSV run `python -m src.data`. Missing values remain blank in the cleaned CSV and are imputed inside each training fold, preventing leakage. Do not train on additional records without re-evaluating the model.

Use Python 3.11 and run all commands from the project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.eda
python -m src.train
ruff check --select F src tests
pytest -q
mlflow ui --backend-store-uri ./mlruns --port 5000
```

Open http://localhost:5000 for the local experiment UI. `artifacts/metrics.json` reports model selection and final holdout metrics. The code uses an 80/20 stratified split, five-fold stratified CV on training data, and selects by mean CV ROC-AUC. Both models include fold-fitted median/most-frequent imputation, numeric scaling and one-hot categorical encoding. The selected pipeline is saved with joblib; only load trusted model files. CV tuning tables, metrics, models and out-of-fold ROC and confusion plots are logged for each candidate; the plots reuse tuning folds and are descriptive, not unbiased estimates; the selected run records holdout metrics, plots, EDA and the model. Scores vary with software versions and data changes.

## API and local Docker

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/predict -H 'Content-Type: application/json' --data @sample.json
curl -s http://localhost:8000/metrics
```

The probability is for class 1, while `confidence` is the selected class probability; the threshold is 0.5. The input fields follow the original UCI coding, not recoded Kaggle variants. `ca` and `thal` may be null; other fields are required. API logs contain status only, not patient features. The monitoring endpoint exposes aggregate Prometheus counters and inference latency. Per-run model artifacts are associated with their MLflow run IDs; this project does not register models in the MLflow Model Registry. FastAPI also exposes `/docs`.

The image uses `requirements-serve.txt` to install inference dependencies only. A local Docker build and smoke test were completed; see `artifacts/docker-smoke-test.json` and `artifacts/docker-container.log`. Train first, then:

```bash
docker build -t heart-api:local .
docker run --rm -p 8000:8000 heart-api:local
# Run the curl commands above in another shell.
```

## Kubernetes deployment

If the project-local Kubernetes tools have been installed, make them available in your shell with `export PATH="$PWD/.tools:$PATH"`. A working Docker daemon or another supported Minikube driver is also required.

For Minikube, after building with the local Docker daemon, run:

```bash
minikube start
minikube image load heart-api:local
kubectl apply -f k8s/deployment.yaml
kubectl rollout status deployment/heart-api
kubectl get pods,service
kubectl port-forward service/heart-api 8000:80
# In another shell, call /health, /predict and /metrics as above.
```

Alternatively use `minikube tunnel` to provision the LoadBalancer IP; in a cloud cluster push the image to a registry, replace the image reference, and configure access controls and TLS. Kubernetes resources include readiness/liveness probes and resource limits. The Prometheus scrape annotations are available for a configured Prometheus installation; no Grafana instance is included.

## Verified local k3d deployment

A dedicated local cluster named `heart-assignment` was created with k3d v5.9.0 and K3s v1.31.5. The `heart-api` deployment rolled out with two ready replicas and a LoadBalancer service; a request from inside the cluster returned HTTP 200. See `artifacts/kubernetes-status.txt`, `artifacts/kubernetes-smoke-test.json` and `artifacts/kubernetes-metrics-check.txt` for captured output. This older K3s release is for the local coursework demonstration; update and validate Kubernetes components before any production use.

The cluster-specific kubeconfig, which contains credentials, is stored locally at `.tools/heart-assignment.kubeconfig` and is excluded from Git. To inspect the running cluster and access the service locally:

```bash
export KUBECONFIG="$PWD/.tools/heart-assignment.kubeconfig"
.tools/kubectl get nodes,pods,service
.tools/kubectl port-forward --address 127.0.0.1 service/heart-api 8000:80
```

If the cluster is stopped, start it using `sg docker -c '.tools/k3d cluster start heart-assignment'`, or use `k3d` directly from a session with Docker group access. The kubeconfig applies only to this machine and cluster; do not commit or share it. The standalone Docker test container currently listens on 127.0.0.1:18080.

## CI and submission evidence

The GitHub Actions workflow lints, tests, runs EDA and trains, builds the Docker image, smoke-tests the container, then uploads generated artifacts and MLflow files even on failure. Push this directory to the repository and inspect Actions. Add actual workflow and deployment screenshots and a short screen recording to your submission. `screenshots/README.md` describes evidence to capture. No public URL is assumed.

This small historical dataset is unsuitable for clinical decisions: external validation, calibration, privacy, security, drift detection, and clinical review are necessary before real-world use.

## Final submission report and evidence

The 10-page report for Balasubramanian D (2025aa05773) documents the BITS virtual-lab run, model results, CI validation, Kubernetes deployment and monitoring.

- [Final report (PDF)](Heart_MLOps_Final_Report.pdf)
- [Final report (Word)](Heart_MLOps_Final_Report.docx)
- [Selected execution screenshots](screenshots/)

The walkthrough video is to be recorded and submitted separately.
