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
python -m pytest -q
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

## Verified BITS lab Kubernetes deployment

The final report and screenshots document the `heart-lab` k3d cluster with K3s v1.35.5+k3s1, two ready API replicas, successful service prediction, and per-pod monitoring. A ClusterIP service is exposed through Traefik Ingress. Health and prediction were verified from the lab host at http://127.0.0.1:18081. The Docker API is available at `http://127.0.0.1:18080` inside the lab.

Keep project files in `~/workspace/MLOps-Assignment1`. Download k3d v5.9.0 from its official GitHub release into `.tools/k3d`, then use:

```bash
.tools/k3d cluster create heart-lab --api-port 127.0.0.1:16443 --kubeconfig-update-default=false --kubeconfig-switch-context=false
docker tag heart-api:lab heart-api:local
.tools/k3d image import heart-api:local --cluster heart-lab
docker exec -i k3d-heart-lab-server-0 kubectl apply -f - < k8s/deployment.yaml
docker exec k3d-heart-lab-server-0 kubectl rollout status deployment/heart-api
docker exec k3d-heart-lab-server-0 kubectl get nodes,pods,deployment,service
```

Refer to the final report for setup, prediction and monitoring results. Do not commit cluster credentials or local environments.

## CI and submission evidence

The GitHub Actions workflow lints, tests, runs EDA and trains, builds the Docker image, smoke-tests the container, then uploads generated artifacts and MLflow files even on failure. The hosted workflow passed and selected execution screenshots are included in screenshots/. The final report documents the verified BITS lab deployment. The walkthrough video is included in videos/; no public API URL is claimed.

This small historical dataset is unsuitable for clinical decisions: external validation, calibration, privacy, security, drift detection, and clinical review are necessary before real-world use.

## Final submission report and evidence

The 10-page report for Balasubramanian D (2025aa05773) documents the BITS virtual-lab run, model results, CI validation, Kubernetes deployment and monitoring.

- [Final report (PDF)](2025aa05773_MLops_Assignment1_Report.pdf)
- [Final report (Word)](2025aa05773_MLops_Assignment1_Report.docx)
- [Selected execution screenshots](screenshots/)

The original walkthrough video is attached to the GitHub Release linked below.

## Verified Kubernetes Ingress access

Apply both manifests, then publish the Traefik HTTP port on the lab loopback interface:

```bash
docker exec -i k3d-heart-lab-server-0 kubectl apply -f - < k8s/deployment.yaml
docker exec -i k3d-heart-lab-server-0 kubectl apply -f - < k8s/ingress.yaml
docker exec k3d-heart-lab-server-0 kubectl rollout status deployment/traefik -n kube-system --timeout=180s
.tools/k3d node edit k3d-heart-lab-serverlb --port-add 127.0.0.1:18081:80
curl --fail http://127.0.0.1:18081/health
curl --fail -X POST http://127.0.0.1:18081/predict -H 'Content-Type: application/json' --data @sample.json
docker exec k3d-heart-lab-server-0 kubectl get ingress,service,pods
```

Add the port mapping once per cluster. Verified output: health ready, prediction 0, disease probability 0.12543, confidence 0.87457, Traefik Ingress address 172.18.0.2 and two Running API pods. Open http://127.0.0.1:18081/docs inside the lab for Swagger UI.

## Walkthrough video

[Download the original MP4 demo](https://github.com/2025aa05773-balasubramanian/MLOps-Assignment1/releases/download/v1.0-demo/2025aa05773_MLOps_Assignment1_Demo.mp4)

The original, unmodified recording is available under [GitHub Releases](https://github.com/2025aa05773-balasubramanian/MLOps-Assignment1/releases/tag/v1.0-demo). Duration: approximately 7 minutes 16 seconds; size: 143.46 MiB; normal playback speed. Use this original for submission instead of the earlier compressed copy. The final report and Ingress screenshot document the subsequent verified Ingress configuration.
