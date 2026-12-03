# Iris ML — AWS CodeBuild Test Repo

A minimal, self-contained scikit-learn ML project designed to test **GitHub → AWS CodeBuild** integration (webhooks, build execution, JUnit test reporting, and artifact generation).

Uses scikit-learn's built-in Iris dataset so builds run quickly with zero external data downloads.

## Project Structure

```text
.
├── buildspec.yml           # AWS CodeBuild specification (install, test, train, infer, artifacts)
├── configs/
│   └── train_config.yaml   # Dataset, model, and artifact settings
├── pyproject.toml          # Package & pytest metadata
├── requirements.txt        # Runtime ML dependencies
├── requirements-dev.txt    # Runtime + test dependencies
├── src/
│   ├── __init__.py
│   ├── config.py           # YAML config loader
│   ├── data.py             # Iris dataset loading & stratified split
│   ├── model.py            # LogisticRegression pipeline, evaluation & joblib persistence
│   ├── train.py            # Training CLI entrypoint
│   └── predict.py          # Inference CLI entrypoint
└── tests/
    ├── __init__.py
    ├── test_data.py        # Dataset & config unit tests
    └── test_pipeline.py    # End-to-end train + predict tests
```

## Local Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

# Run unit tests
pytest -v

# Train model (writes artifacts/model.joblib and artifacts/metrics.json)
python -m src.train --config configs/train_config.yaml

# Run sample prediction
python -m src.predict --model artifacts/model.joblib --features 5.1 3.5 1.4 0.2
```

## AWS CodeBuild Setup

1. Push this repository to GitHub.
2. In **AWS CodeBuild**, create a new build project:
   - **Source provider**: GitHub (connect via OAuth / GitHub App / CodeConnections) and select this repo.
   - **Primary source webhook events**: Enable *"Rebuild every time a code change is pushed to this repository"* and select `PUSH` (and optionally `PULL_REQUEST_CREATED` / `PULL_REQUEST_UPDATED`).
   - **Environment**: Managed image, e.g. Ubuntu (`aws/codebuild/standard:7.0`) or Amazon Linux (`aws/codebuild/amazonlinux-x86_64-standard:5.0`).
   - **Buildspec**: Use a buildspec file (defaults to `buildspec.yml` at the repo root).
   - **Artifacts** *(optional)*: Configure an S3 bucket to receive `artifacts/model.joblib`, `artifacts/metrics.json`, and `reports/pytest-report.xml`.
3. Push any commit to trigger a build and verify:
   - `pre_build` runs `pytest` and publishes JUnit XML reports.
   - `build` trains the model and executes a sample prediction.
   - `post_build` prints the generated `artifacts/metrics.json`.
