
# Production-Oriented MLOps Blueprint for Classification & Decisioning

[![CI](https://github.com/SL14-SL/mlops-churn-prediction/actions/workflows/main.yml/badge.svg?branch=main)](https://github.com/SL14-SL/mlops-churn-prediction/actions/workflows/main.yml)
[![Security](https://github.com/SL14-SL/mlops-churn-prediction/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/SL14-SL/mlops-churn-prediction/actions/workflows/security.yml)
[![Terraform](https://github.com/SL14-SL/mlops-churn-prediction/actions/workflows/terraform.yml/badge.svg?branch=main)](https://github.com/SL14-SL/mlops-churn-prediction/actions/workflows/terraform.yml)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)

End-to-end MLOps blueprint for operating classification models and
translating model predictions into cost-aware business decisions.

Customer churn prediction and retention decisioning serve as the
reference use case.

The project demonstrates reproducible data pipelines, controlled model
promotion, atomic serving releases, monitoring, guarded retraining,
rollback, and automated cloud deployment.

## Business Value

- **More than a risk score:** Translate predicted probabilities into
  actionable recommendations using customer value, intervention costs,
  expected uplift, and campaign constraints.
- **Reduced manual work:** Automate recurring predictions, customer
  prioritization, monitoring, and candidate training.
- **Controlled model updates:** Replace production models only when
  business-value and statistical-quality requirements are satisfied.
- **Operational reliability:** Validate complete serving bundles,
  monitor application health, and restore previous working releases.
- **Traceable decisions:** Connect predictions and retention actions
  to model versions, datasets, and serving releases.

The reusable architecture can also support lead scoring, conversion
prediction, subscription cancellation, and customer-risk assessment.

## Application Preview

![Churn lifecycle monitoring dashboard](docs/images/classification-dashboard-overview.png)

The Streamlit dashboard combines prediction activity, retention decisions,
delayed-label performance, simulated business outcomes, and model
lifecycle events.

### Case Studies

- [English Case Study (PDF)](docs/churn_prediction_case_study_en.pdf)
- [Deutsche Case Study (PDF)](docs/churn_prediction_case_study_de.pdf)

## Features

### Data and Model Development

- Validated and versioned datasets.
- Reproducible feature engineering.
- Prefect training orchestration.
- MLflow experiment tracking and model registry.

### Inference and Business Decisioning

- Authenticated single and batch predictions.
- Configurable classification thresholds.
- Expected-value-based retention recommendations.
- Customer prioritization, campaign simulation, and prediction explanations.
- Downloadable results and prediction lineage.

### Governed Model Lifecycle

- Explicit initial Champion bootstrap.
- Champion/challenger evaluation with statistical and business-value gates.
- Reference-distribution safety evaluation.
- Immutable serving releases with checksummed manifests.
- Atomic activation, semantic verification, and rollback.

### Monitoring and Retraining

- Runtime data-quality checks and feature-drift detection.
- Delayed-label classification and business monitoring.
- Evidence-based retraining with cooldown and workload limits.
- Prometheus, Grafana, and Alertmanager integration.
- Optional lifecycle and operational webhook notifications.

### Deployment and Quality Assurance

- Reproducible local Docker Compose environment.
- Terraform-managed Google Cloud infrastructure.
- Private MLflow service with persistent registry metadata.
- Keyless GitHub Actions authentication.
- Automated tests, container smoke tests, and vulnerability scanning.
- Independent application-revision and model-release rollback.

## Architecture

```mermaid
flowchart TD
    A["Raw Customer Data"] --> B["Data Validation and Features"]
    B --> C[("Versioned Dataset")]
    C --> D["Prefect Training Flow"]
    D --> E["Candidate Evaluation"]
    E --> F{"Promotion Gates Pass?"}

    F -->|No| G["Keep Current Champion"]
    F -->|Yes| H["Register Champion in MLflow"]

    H --> I["Publish Immutable Serving Release"]
    I --> J["Activate and Verify Bundle"]
    J -->|Success| K["FastAPI Prediction and Decision Service"]

    G -.-> K
    K --> L[("Prediction and Decision History")]
    M["Delayed Ground Truth"] --> N["ML and Business Monitoring"]
    L --> N
    N --> O{"Retraining Required?"}

    O -->|Yes| D
    O -->|No| P["Continue Monitoring"]
    P --> N

    J -->|Verification Failure| R["Restore Previous Release"]
    R -->|Verified Recovery| K

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    classDef terracotta fill:#F3E2DC,stroke:#BF735F,color:#633C32
    classDef pending fill:#FFF2D6,stroke:#C9A04A,color:#70591E

    class A,C,L,M infrastructure
    class B,D,E,H,I,J,N,P automation
    class F,O pending
    class G,R terracotta
    class K success

    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

The diagram represents the recurring lifecycle after the initial
Champion has been bootstrapped.

Training, model selection, serving-release publication, and online
inference are separate responsibilities.

See [System Architecture](docs/architecture.md).

## Business Decisioning

The decision engine combines predicted churn probability,
customer value, intervention costs, and assumed uplift to select
retention recommendations under configured campaign constraints.

Supported actions include `offer_discount`, `send_email`,
and `no_action`.

![Churn probability distribution and retention recommendations](docs/images/classification-churn-probability-distribution-retention-actions.png)

The [Business Decision Policy](docs/decision-policy.md) describes
expected-value decisioning, budget-aware prioritization, configuration
parameters, and offline policy-sensitivity analysis.

Business outcomes are simulated. The reference implementation does not
execute retention campaigns or estimate causal treatment effects.

## Prediction and Decision API

The FastAPI application exposes prediction, prioritization,
campaign simulation, explainability, and lifecycle operations.

Example prediction response (abridged):

```json
{
  "predictions": [
    {
      "customer_id": "7590-VHVEG",
      "churn_probability": 0.52,
      "customer_value": 358.2,
      "action": "offer_discount",
      "expected_value": 46.08
    }
  ],
  "status": "success",
  "metadata": {
    "release_id": "release-...",
    "model_version": "1"
  }
}
```

Prediction batches preserve request, prediction, and serving-release
lineage. Persistence failures are reported without discarding an
otherwise successful prediction response.

See [Prediction and Decision API](docs/api.md) for all endpoints,
authentication, response contracts, and persistence behavior.

## Model Lifecycle Management

| Mechanism | Purpose |
|---|---|
| Champion/challenger evaluation | Promote candidates only when quality and business-value gates pass |
| Reference safety gates | Limit degradation on the original data distribution |
| Immutable serving releases | Bind model version, schema, threshold, and lineage |
| Atomic activation | Preserve the previous working bundle if loading fails |
| Delayed-label monitoring | Evaluate predictions when actual outcomes become available |
| Guarded retraining | Require sufficient evidence before candidate training |
| Rollback | Restore a previous validated serving release |

Retraining does not automatically replace the active model.

See [Serving Releases](docs/serving-releases.md) and
[Retraining Policy](docs/retraining-policy.md).

## Validation Results

### Controlled Retraining Experiments

Both experiments compare static and adaptive model lifecycles
using identical ordered customer observations and effective labels.

Performance is measured as rolling F1 over the latest 150 released
labels. Business impact is expressed as cumulative simulated profit
difference between the adaptive and static branches.

#### Controlled Concept Drift

An audited synthetic target-label shift within a defined customer
cohort demonstrates successful adaptation through guarded model
promotion.

![Controlled concept drift and adaptive model promotion](docs/images/churn_concept_drift_comparison.png)

#### Customer-cohort Shift

Changing the composition of incoming customers while retaining
original features and labels demonstrates candidate training
without replacing the existing Champion.

![Customer-cohort shift and controlled non-promotion](docs/images/churn_cohort_shift_comparison.png)

Together, these experiments demonstrate both intended outcomes:
adaptation when sufficient improvement is established, and retaining
the current model when replacement is not justified.

See [Evaluation](docs/evaluation.md) for methodology, reproducibility
instructions, audit artifacts, and interpretation boundaries.

### Operational Monitoring

The local monitoring stack provides service-level visibility
independently from ML and business monitoring.

![Grafana API service-level monitoring](docs/images/classification-grafana-slo-overview.png)

See [Monitoring, SLOs and Alerting](docs/monitoring-and-slos.md)
for metrics, dashboards, alert rules, and validation commands.

### Google Cloud Deployment

The demonstrated deployment includes a Cloud Run prediction API,
private MLflow service, persistent Cloud SQL metadata, and GCS
artifact storage.

| Validation | Recorded Result |
|---|---|
| Terraform-managed deployment | Passed |
| Private MLflow access | Passed |
| Production Champion bootstrap | Passed |
| Serving-release lineage verification | Passed |
| Semantic prediction verification | Passed |
| Application revision rollback | Passed |
| Controlled infrastructure teardown | Passed |

![Production serving lineage and semantic prediction verification](docs/images/classification-production-verification.png)

The demonstration was verified on 6 October 2026 and subsequently
torn down. The screenshots are recorded evidence, not live endpoints.

See [Google Cloud Architecture and Deployment](docs/gcp-architecture.md)
for infrastructure details and verification evidence.

### Automated Verification

GitHub Actions runs linting, automated tests, API container smoke tests,
dependency auditing, vulnerability scans, and Terraform validation.

See [Evaluation](docs/evaluation.md) for verification coverage
and recorded CI/CD evidence.

## Technology Stack

| Component | Technology |
|---|---|
| Application | Python 3.12 |
| Machine Learning | scikit-learn, XGBoost |
| Data Processing and Validation | pandas, Pandera |
| Inference API | FastAPI, Uvicorn |
| Workflow Orchestration | Prefect |
| Experiment Tracking and Registry | MLflow |
| Dashboard | Streamlit |
| Metrics and Alerting | Prometheus, Grafana, Alertmanager |
| Database | PostgreSQL, Cloud SQL |
| Storage | Local filesystem, Google Cloud Storage |
| Dependency Management | uv |
| Containerization | Docker, Docker Compose |
| Infrastructure as Code | Terraform |
| Cloud Platform | Google Cloud Run, Artifact Registry, Secret Manager |
| Testing and Code Quality | pytest, Ruff |
| CI/CD and Security | GitHub Actions, Trivy |

## Quick Start

Run the local MLOps stack using Docker Compose and the reference
Telco Customer Churn dataset.

### Requirements

Python 3.12, uv, Docker Compose, GNU Make, curl, jq, and the
reference dataset.

### Prepare the Project

```bash
git clone https://github.com/SL14-SL/mlops-churn-prediction.git
cd mlops-churn-prediction
cp .env.example .env
```

Set a local development `API_KEY` in `.env`.

Download the
[Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
and place it at `data/raw/Telco-Customer-Churn.csv`.

Raw data is excluded from version control. Users are responsible
for complying with the original dataset license and usage conditions.

### Start the Local Stack

```bash
make setup
source .venv/bin/activate
make dev-up
make wait-prefect
```

### Bootstrap and Verify Serving

```bash
make train-bootstrap
curl -fsS http://localhost:8000/readyz | jq .
make predict-test
```

Bootstrap is intended only for an empty local MLflow registry.

### Run the Lifecycle Demo

```bash
make demo-churn-lifecycle
```

The demo simulates prediction batches, delayed labels, monitoring
updates, and retraining decisions.

| Service | Open Locally |
|---|---|
| FastAPI | [localhost:8000/docs](http://localhost:8000/docs) |
| Streamlit | [localhost:8501](http://localhost:8501) |
| MLflow | [localhost:5000](http://localhost:5000) |
| Prefect | [localhost:4200](http://localhost:4200) |
| Grafana | [localhost:3000](http://localhost:3000) |
| Prometheus | [localhost:9090](http://localhost:9090) |
| Alertmanager | [localhost:9093](http://localhost:9093) |

Stop the local stack with `make dev-down`.

See [Local Development](docs/local-development.md) for additional
configuration and operational commands.

See [Evaluation](docs/evaluation.md) to reproduce the controlled
retraining experiments.

## Testing

```bash
make check
```

This runs Ruff, unit and integration tests, and Docker Compose
configuration validation.

Additional verification commands and test coverage are documented
in [Evaluation](docs/evaluation.md).

## Documentation

| Document | Contents |
|---|---|
| [System Architecture](docs/architecture.md) | Component boundaries, data flows and trust boundaries |
| [Local Development](docs/local-development.md) | Installation, local demonstrations and development |
| [Prediction and Decision API](docs/api.md) | Endpoints, authentication, responses and lineage |
| [Business Decision Policy](docs/decision-policy.md) | Expected value, budget constraints and policy analysis |
| [Serving Releases](docs/serving-releases.md) | Immutable artifacts, atomic activation and rollback |
| [Retraining Policy](docs/retraining-policy.md) | Evidence-based training and promotion gates |
| [Monitoring, SLOs and Alerting](docs/monitoring-and-slos.md) | Operational, model and business monitoring |
| [Evaluation](docs/evaluation.md) | Controlled experiments, reproducibility and verification |
| [Google Cloud Architecture and Deployment](docs/gcp-architecture.md) | Managed infrastructure and deployment evidence |
| [Operational Reliability](docs/operational-reliability.md) | Incident assessment and recovery mechanisms |

## Demo Scope

The project is a production-oriented engineering blueprint,
not a continuously operated managed service.

- Retention actions are recommendations rather than executed interventions.
- Intervention uplift is assumed rather than causally measured.
- Controlled experiments do not establish commercial effectiveness.
- Streamlit, Prometheus, Grafana, and Alertmanager run locally
  and are not provisioned by the Google Cloud Terraform stack.
- Prediction-batch persistence has been verified locally;
  verification against a real GCS bucket remains open.
- Database backups do not establish a tested disaster-recovery process.
- The demonstrated cloud infrastructure is no longer running.

Customer-specific production deployments require additional assessment
of data contracts, security, access controls, operational requirements,
scaling, and recovery objectives.

## Related Projects

- [MLOps Sales Forecasting](https://github.com/SL14-SL/mlops-sales-forecasting) —
  Time-series forecasting with reusable MLOps lifecycle components,
  temporal features, and regression monitoring.
- [MLOps Project Template](https://github.com/SL14-SL/mlops-project-template) —
  Reusable project generation for classification and forecasting
  systems with selectable implementation tiers.
- [Customer Segmentation Assistant](https://github.com/SL14-SL/llm-customer-segmentation-assistant) —
  Natural-language analytics and controlled exploration of
  customer segments and churn probabilities.
- [Customer Retention Automation](https://github.com/SL14-SL/customer-retention-automation) —
  Retention workflow orchestration, human approval, and
  controlled action processing.

## Usage

This repository is provided for portfolio, demonstration
and evaluation purposes.

Local execution for technical evaluation is permitted.

Commercial use, redistribution and incorporation into
third-party products require prior written permission,
except where otherwise permitted by applicable law
or existing license rights.
