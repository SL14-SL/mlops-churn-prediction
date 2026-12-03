
# Google Cloud Architecture and Deployment

[Back to project overview](../README.md)

The project demonstrates a production-oriented Google Cloud deployment
with Terraform-managed infrastructure, automated container deployment,
persistent model-registry metadata, and controlled serving verification.

The recorded cloud demonstration was successfully verified on
6 October 2026 and subsequently torn down.

The screenshots document that deployment rather than a currently
available service.

## Cloud Architecture

```mermaid
flowchart TD
    GH["GitHub Actions"] --> WIF["Workload Identity Federation"]
    WIF --> TF["Terraform Infrastructure"]
    GH --> AR["Artifact Registry"]

    TF --> API["Cloud Run Prediction API"]
    TF --> ML["Private Cloud Run MLflow"]
    TF --> SQL[("Cloud SQL PostgreSQL")]
    TF --> GCS[("Google Cloud Storage")]
    TF --> SM["Secret Manager"]

    AR --> API
    AR --> ML

    U["Authenticated Client"] --> API
    PF["Prefect Cloud Training"] --> ML
    PF --> GCS

    API -->|"Authenticated Model Loading"| ML
    API -->|"Serving Release"| GCS
    ML -->|"Registry Metadata"| SQL
    ML -->|"Model Artifacts"| GCS

    SM --> API
    SM --> ML

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF

    class GH,WIF,AR,SQL,GCS,SM,U infrastructure
    class TF,ML,PF automation
    class API success

    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

## Managed Infrastructure

| Resource | Responsibility |
|---|---|
| Cloud Run API | Churn inference and retention decisions |
| Private Cloud Run MLflow | Experiment tracking and model registry |
| Cloud SQL PostgreSQL | Persistent MLflow metadata |
| Google Cloud Storage | Datasets, serving releases, schemas and model artifacts |
| Artifact Registry | Versioned API and MLflow container images |
| Secret Manager | Application and database credentials |
| Workload Identity Federation | Keyless GitHub Actions authentication |
| Dedicated service accounts | Deployment, API, MLflow and training identities |
| Terraform state bucket | Protected and versioned infrastructure state |
| Prefect Cloud | External training orchestration |

Infrastructure ownership is separated into bootstrap resources
and environment-specific application resources.

![Verified Cloud Run API and private MLflow services](images/classification-cloud-run-service.png)

## Automated Deployment

GitHub Actions separates continuous verification from explicitly
triggered cloud deployments.

The deployment lifecycle includes:

1. Terraform initialization and validation.
2. Infrastructure planning.
3. Provisioning foundational resources.
4. Database and secret configuration.
5. API and MLflow container image publication.
6. Cloud Run deployment planning.
7. Infrastructure application and service readiness checks.

Container images are tagged with the corresponding Git commit SHA.

Planning-only executions do not apply infrastructure or publish
container images.

The deployment workflow rejects destructive Cloud Run changes.

GitHub Environment approval mechanisms can provide an additional
deployment authorization layer where configured.

![Cloud Run API deployment revision](images/classification-cloud-run-deployment.png)

## Persistent MLflow Platform

MLflow runs as a private Cloud Run service backed by Cloud SQL
PostgreSQL and Google Cloud Storage.

Registry metadata and model artifacts persist independently of
application container revisions.

Authorized API and training identities access MLflow through
renewable Cloud Run identity tokens.

The prediction API loads the exact numeric model version referenced
by the active serving release.

MLflow must be available during model loading and reload operations.
Normal prediction requests use the validated in-memory serving bundle.

The implementation does not require registry access for every
prediction request.

## Production Model Lifecycle

Cloud infrastructure readiness and model-serving readiness are
separate concerns.

The model lifecycle includes:

- Explicit bootstrap of an empty production registry.
- Reproducible dataset preparation and training.
- MLflow experiment tracking and model registration.
- Champion/challenger evaluation.
- Immutable serving-release publication.
- API reload and semantic prediction verification.

Forced candidate training does not bypass the promotion policy.

See [Retraining Policy](retraining-policy.md) and
[Serving Releases](serving-releases.md).

## Deployment Verification

Cloud Run service readiness alone does not establish correct
model-serving behavior.

The semantic verification process checks:

- API liveness and readiness.
- Active GCS serving-release pointer.
- Numeric model version and MLflow run lineage.
- Serving-release identity.
- Successful representative prediction.
- Valid probability and decision output.

![Production serving lineage and semantic prediction verification](images/classification-production-verification.png)

The recorded demonstration successfully verified the deployed
application and model-serving path.

## Controlled Rollback

Application and model rollbacks are independent operations.

| Rollback Type | Behavior |
|---|---|
| Application revision | Route Cloud Run traffic to a selected previous revision |
| Model serving release | Restore a previous validated serving-release pointer |

The application rollback workflow verifies traffic assignment
and serving readiness.

Model rollback restores a complete serving bundle without
rebuilding the application image.

The recorded application revision rollback was successfully
verified on 6 October 2026.

![Successful GitHub Actions revision rollback](images/classification-github-actions-rollback.png)

![Cloud Run traffic restored to a previous API revision](images/classification-cloud-run-rollback.png)

## Security and Access Boundaries

The cloud implementation includes:

- Keyless deployment authentication through Workload Identity Federation.
- Dedicated runtime and training service identities.
- Private MLflow access through Cloud Run IAM.
- Secret Manager integration.
- API-key authentication for protected application endpoints.
- Non-root application containers.
- Checksummed serving artifacts.
- Explicit environment separation.

Cloud Run IAM can additionally restrict access to the prediction API.

The recorded portfolio demonstration permitted public network access
to the API while retaining application-key authentication.

## Monitoring and Persistence Boundaries

Prediction records are stored in separate Parquet batches with
prediction, request and serving-release lineage.

Structured application logs contain technical metadata rather
than customer records or prediction scores.

Persistent prediction storage is supported through configured
Google Cloud Storage paths.

Prediction-batch persistence across container recreation has
been verified locally. Persistence against a real GCS bucket
remains to be verified in a subsequent cloud deployment.

Streamlit, Prometheus, Grafana and Alertmanager are part of the
local Docker Compose environment.

The current Terraform deployment does not provision these
monitoring components in Google Cloud.

See [Monitoring, SLOs and Alerting](monitoring-and-slos.md).

## Infrastructure Teardown

Application infrastructure and bootstrap resources have separate
lifecycles.

Deletion protection and protected Terraform state reduce the
risk of accidental infrastructure removal.

The recorded demonstration completed a controlled teardown:

| Verification | Result |
|---|---|
| Application resources destroyed | 29 |
| Bootstrap resources destroyed | 18 |
| Application Terraform state | Empty |
| Bootstrap Terraform state | Empty |
| Remaining managed demo resources | None reported |

The Google Cloud project itself was retained.

## Deployment Scope

The demonstrated infrastructure provides a reproducible foundation
for cloud-hosted machine learning inference and lifecycle management.

Customer-specific production deployments require additional
assessment of:

- Infrastructure and access requirements.
- Data protection and retention policies.
- Operational monitoring and incident management.
- Backup and restoration requirements.
- Availability and scaling objectives.
- Resource consumption and operating costs.

The recorded deployment does not establish continuous production
availability or enterprise disaster-recovery guarantees.

## Related Documentation

- [System Architecture](architecture.md)
- [Local Development](local-development.md)
- [Serving Releases](serving-releases.md)
- [Retraining Policy](retraining-policy.md)
- [Monitoring, SLOs and Alerting](monitoring-and-slos.md)
- [Operational Reliability](operational-reliability.md)
