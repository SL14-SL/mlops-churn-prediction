# System Architecture

## Purpose

This document describes the runtime components, ownership boundaries and data
flows of the customer-churn platform. Training, model selection, release
publication and online serving are separated so they can be tested and operated
independently.

## High-Level Architecture


```mermaid
flowchart TD
    A["Raw Customer Data"] --> B["Validation and Features"]
    B --> C[("Versioned Dataset Snapshot")]
    C --> D["Prefect Training Flow"]
    D --> E["Candidate Evaluation"]
    E --> F["MLflow Registry"]
    F --> G["Immutable Serving Release"]
    G --> H["Active Release Pointer"]
    H --> I["FastAPI Decision Service"]
    I --> J["Predictions and Delayed Labels"]
    J --> K["Monitoring and Retraining Policy"]
    K -->|Signals| D
    I -->|Verification Failure| L["Rollback"]

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    classDef terracotta fill:#F3E2DC,stroke:#BF735F,color:#633C32

    class A,C,F,H infrastructure
    class B,D,E,G,J,K automation
    class I success
    class L terracotta

    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```


## Component Responsibilities

| Component | Responsibility | Persistent information |
|---|---|---|
| Data pipeline | Schema validation, preprocessing and feature construction | Validated data and feature tables |
| Dataset versioning | Stable dataset identity and lineage metadata | Dataset snapshots and metadata |
| Prefect | Training and retraining orchestration | Flow and task-run metadata |
| MLflow | Experiments, metrics and registered model versions | Cloud SQL metadata and GCS model artifacts |
| GCS | Datasets, serving artifacts and immutable serving releases | Versioned objects |
| Secret Manager | Supplies API and MLflow database credentials | Versioned secrets |
| Serving release storage | Immutable manifests and inference artifacts | Versioned release directories and active pointer |
| FastAPI | Request validation, inference and business decisions | Process-local active `ServingBundle` |
| Prediction logger | Batch persistence with prediction, request and release lineage; technical stdout events | Separate date-partitioned Parquet batches and legacy history read compatibility |
| ML monitoring | Data quality, drift and delayed-label performance | Monitoring history and retraining state |
| Prometheus | Runtime metric collection and alert-rule evaluation | Time-series metrics |
| Grafana | SLO and service visualization | Provisioned dashboards |
| Alertmanager | Alert grouping and routing | Alert state |
| Terraform | Google Cloud resource definitions | Terraform state |
| GitHub Actions | Validation, scanning, image publication and deployment | Workflow history |

## Internal Code Boundaries

| Layer | Main modules | Responsibility |
|---|---|---|
| Flow orchestration | `flows/training_flow.py`, `flows/auto_retrain_flow.py` | Coordinate lifecycle steps |
| Deployment orchestration | `flows/deployment_flow.py`, `flows/tasks/serving_tasks.py` | Publish, reload, verify and roll back releases |
| HTTP transport | `src/mlops_churn_prediction/api/app.py`, `src/mlops_churn_prediction/api/schema.py` | Endpoints, authentication and response contracts |
| API services | `src/mlops_churn_prediction/api/services.py` | Shared pipeline invocation and business-result helpers |
| Inference | `src/mlops_churn_prediction/inference/pipeline.py`, `src/mlops_churn_prediction/inference/adapters.py` | Feature alignment and model execution |
| Decisioning | `src/mlops_churn_prediction/inference/decision.py` | Retention action and expected-value policy |
| Serving state | `src/mlops_churn_prediction/inference/serving_bundle.py`, `src/mlops_churn_prediction/inference/model_manager.py` | Load and validate one complete bundle |
| Release lifecycle | `src/mlops_churn_prediction/inference/releases/` | Manifests, storage, publication and active-pointer operations |
| Training | `src/mlops_churn_prediction/training/` | Training, evaluation, explainability and registration |
| Monitoring | `src/mlops_churn_prediction/monitoring/` | Data quality, drift, delayed labels, costs and retraining signals |
| Storage | `src/mlops_churn_prediction/storage/` | Local and cloud filesystem operations |


## Training and Promotion Flow


```mermaid
flowchart TD
    A["Prepare and Snapshot Data"] --> B["Train Candidate"]
    B --> C["Recent-production Evaluation"]
    C --> D{"Recent Gates Pass?"}
    D -->|No| E["Keep Current Champion"]
    D -->|Yes| F["Reference Safety Evaluation"]
    F --> G{"Safety Gates Pass?"}
    G -->|No| E
    G -->|Yes| H["Register and Assign Champion"]
    H --> I["Publish Immutable Release"]
    I --> J["Reload and Verify API"]

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    classDef terracotta fill:#F3E2DC,stroke:#BF735F,color:#633C32
    classDef pending fill:#FFF2D6,stroke:#C9A04A,color:#70591E

    class A infrastructure
    class B,C,F,H,I automation
    class D,G pending
    class E terracotta
    class J success

    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

Recent labeled production data is the primary promotion dataset when available.
The policy optimizes recent business value while enforcing configurable
non-regression tolerances for classification quality. Reference validation is a
separate safety layer protecting the original data distribution.

Retraining execution and Champion promotion are intentionally separate
lifecycle events.

`--force` bypasses the pre-training decision to skip a run. It does not bypass
the Champion/challenger promotion policy. A fresh registry requires the
explicit `--bootstrap` path.

## Serving Architecture

MLflow and serving-release storage have different responsibilities:

- MLflow is the source of truth for experiments and registered model versions.
- A serving release fixes the exact numeric model version, feature schema,
  decision threshold and prediction probe.
- The active pointer selects one complete release.
- The API replaces its in-memory bundle only after the new bundle has loaded
  and validated successfully.

This prevents mixed states such as a new model with an old schema or an updated
decision threshold with stale model metadata.

The `/readyz`, `/health`, `/metrics` and prediction routes all reflect the same
active bundle. A failed reload leaves the previous bundle available.

## Prediction and Decision Flow


```mermaid
flowchart TD
    A["Authenticated Request"] --> B["Schema and Data-quality Validation"]
    B --> C["Feature Engineering"]
    C --> D["Feature-schema Alignment"]
    D --> E["Churn Probability"]
    E --> F["Customer-value Estimate"]
    F --> G["Retention Decision"]
    G --> H["Response and Prediction Log"]

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF

    class A infrastructure
    class B,C,D,E,F,G automation
    class H success

    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

Customer identifiers are retained for response and monitoring lineage but are
not used as predictive model features.

## Environment Topology

### Local development

Docker Compose starts:

- FastAPI;
- PostgreSQL;
- MLflow;
- Prefect server;
- Prometheus;
- Grafana;
- Alertmanager and the local alert receiver.

The Streamlit dashboard can also be exposed by the project stack. Local runtime
directories hold data, models, monitoring output and serving releases.

### Google Cloud production

Terraform provisions the environment's API and MLflow platform:

- Cloud Run services named `mlops-churn-prediction-<environment>-api` and
  `mlops-churn-prediction-<environment>-mlflow`;
- Cloud SQL PostgreSQL for persistent MLflow metadata;
- Artifact Registry for both container images;
- GCS for datasets, release manifests, schemas and MLflow model artifacts;
- Secret Manager for the API key and MLflow database password;
- dedicated API, MLflow and training service accounts;
- GitHub Actions with Workload Identity Federation.

MLflow is private. The API runtime and authorized training identity invoke it
with renewable identity tokens. MLflow connects to Cloud SQL through the
Cloud SQL connection and accesses its GCS artifacts using its runtime identity.
The API needs MLflow during bundle loading, not for every prediction request.

Prefect Cloud remains an external orchestration service. Streamlit, Prometheus,
Grafana and Alertmanager screenshots show the local Compose stack; they are
not provisioned by the cloud deployment module.

The demonstrated cloud deployment was verified and torn down on 6 October
2026. The screenshots document that run rather than a currently live service.

## Trust Boundaries

| Boundary | Control |
|---|---|
| Client to API | API key and Pydantic request validation |
| GitHub Actions to GCP | Workload Identity Federation |
| API/training process to GCS | Service account and bucket IAM |
| API/training process to MLflow | Cloud Run invoker IAM and renewable identity tokens |
| Release activation | Manifest validation, path containment and checksums |
| Model replacement | Load-before-swap bundle activation |
| Application deployment workflow | Cloud Run service readiness |
| Serving release deployment | Readiness and semantic prediction verification |
| Failed deployment | Active-pointer restoration and reload |

## Reusable and Domain-Specific Layers

Reusable infrastructure includes orchestration, registry integration, serving
releases, health checks, monitoring, rollback, CI/CD and Terraform.

Churn-specific code includes the request fields, classification metrics,
decision threshold, customer-value estimation, retention actions, delayed-label
evaluation and promotion thresholds. These layers are deliberately isolated
from the reusable operational architecture.

The project is derived from the versioned
[MLOps Project Template](https://github.com/SL14-SL/mlops-project-template).

Template updates can be integrated through controlled, reviewable
repository changes while preserving project-specific model,
data, and business logic.

Template updates do not directly modify running deployments.

## Related Documentation

- [Local Development](local-development.md)
- [Prediction and Decision API](api.md)
- [Business Decision Policy](decision-policy.md)
- [Serving Releases](serving-releases.md)
- [Retraining Policy](retraining-policy.md)
- [Monitoring, SLOs and Alerting](monitoring-and-slos.md)
- [Evaluation](evaluation.md)
- [Google Cloud Architecture and Deployment](cloud-architecture.md)
- [Operational Reliability](operational-reliability.md)
