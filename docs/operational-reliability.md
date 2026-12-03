
# Operational Reliability and Incident Response

[Back to project overview](../README.md)

The platform separates application reliability, model-serving
readiness, statistical model quality, and business decision quality.

Its monitoring and recovery mechanisms support structured incident
diagnosis without requiring every failure to trigger retraining
or model rollback.

## Operational Responsibilities

| Component | Operational Responsibility |
|---|---|
| FastAPI | Request handling, inference and decision processing |
| Serving releases | Validated model artifacts and active serving state |
| MLflow | Model registry and experiment lineage |
| Cloud SQL | Persistent production registry metadata |
| Google Cloud Storage | Persistent model and serving artifacts |
| Prefect | Training and retraining orchestration |
| Prometheus | Operational metrics and alert evaluation |
| Alertmanager | Alert grouping and notification routing |
| Grafana | Service-level monitoring |
| Streamlit | Model and business monitoring |

The cloud deployment and local monitoring environment have
separate operational boundaries.

## Incident Classification

| Severity | Meaning | Example |
|---|---|---|
| SEV-1 | Decisions unavailable | API unavailable or no active serving bundle |
| SEV-2 | Severe degradation | Elevated prediction errors or latency |
| SEV-3 | Limited degradation | Monitoring gap or isolated failures |

These classifications provide a foundation for incident
assessment rather than contractual service guarantees.

## Incident Assessment Flow

```mermaid
flowchart TD
    A["Alert or Reported Failure"] --> B["Inspect Service Health and Lineage"]
    B --> C{"Failure Category"}

    C -->|"Infrastructure"| D["Diagnose Service and Dependencies"]
    C -->|"Serving Bundle"| E["Validate Model and Release Artifacts"]
    C -->|"Prediction Errors"| F["Inspect Requests and Processing"]
    C -->|"Model Quality"| G["Evaluate Delayed Labels and Drift"]

    D --> H["Restore Affected Service"]
    E --> I{"Known-good Release Available?"}
    I -->|"Yes"| J["Controlled Model Rollback"]
    I -->|"No"| K["Resolve Artifact or Registry Failure"]

    F --> L["Resolve Prediction Failure"]
    G --> M["Evaluate Retraining Policy"]

    H --> V["Verify Recovery"]
    J --> V
    K --> V
    L --> V
    M --> V

    V --> R{"Recovery Verified?"}
    R -->|"No"| X["Continue Diagnosis or Escalate"]
    R -->|"Yes"| S["Record Incident Outcome"]

    X --> B

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF
    classDef terracotta fill:#F3E2DC,stroke:#BF735F,color:#633C32
    classDef pending fill:#FFF2D6,stroke:#C9A04A,color:#70591E

    class A infrastructure
    class B,D,E,F,G,H,J,K,L,M,V automation
    class C,I,R pending
    class X terracotta
    class S success

    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

This diagram illustrates the documented incident-response approach.
It does not represent an automatically executed remediation workflow.

## Health and Readiness

The API exposes separate health endpoints.

| Endpoint | Purpose |
|---|---|
| `/livez` | Application process liveness |
| `/readyz` | Validated serving-bundle readiness and lineage |
| `/health` | Application and active model status |
| `/metrics` | Operational Prometheus metrics |

A running API process does not necessarily have a valid
model-serving bundle.

Readiness checks expose serving-release identity and model lineage,
allowing operational verification beyond process availability.

## Operational Alerts

| Alert | Investigation Focus |
|---|---|
| `ChurnAPIUnavailable` | Application availability, container state and networking |
| `ChurnServingBundleNotReady` | Release integrity, registry access and model artifacts |
| `ChurnPredictionServerErrorRateHigh` | Prediction exceptions and active release behavior |
| `ChurnPredictionLatencyHigh` | Request volume, batch size, resources and processing latency |

Prometheus evaluates alert conditions over configured time windows.

Alertmanager groups and routes notifications through the
configured receiver.

External Slack delivery is optional.

![Operational API monitoring](images/classification-grafana-slo-overview.png)

See [Monitoring, SLOs and Alerting](monitoring-and-slos.md)
for metric definitions and service objectives.

## Serving Bundle Failures

Serving failures can originate from:

- Missing or invalid serving-release manifests.
- Missing model artifacts or feature schemas.
- Checksum validation failures.
- Unavailable MLflow registry metadata.
- Inaccessible model artifacts.
- Authentication or authorization failures.
- Inconsistent model and release lineage.

The application validates a complete candidate serving bundle
before replacing the active in-memory state.

A failed reload therefore preserves the previous working bundle.

Temporary registry unavailability should not automatically
trigger a replacement model bootstrap.

## Application and Model Recovery

Application rollback and model rollback address different
failure categories.

| Failure Category | Recovery Approach |
|---|---|
| Faulty application revision | Restore a known-good application revision |
| Invalid model-serving release | Restore a previous validated serving release |
| Registry or artifact outage | Restore dependency availability |
| Resource exhaustion | Diagnose workload and infrastructure capacity |
| Invalid client input | Resolve request or integration issues |
| Statistical model degradation | Evaluate the guarded retraining policy |

A model rollback is appropriate only when the failure is
related to the active serving bundle.

Infrastructure failures, invalid requests and unrelated capacity
issues do not automatically justify replacing the model.

See [Serving Releases](serving-releases.md).

## Prediction Reliability

Prediction failures are investigated using:

- Request validation outcomes.
- Application exception logs.
- Serving-release identity.
- Feature-schema compatibility.
- Model output validation.
- Decision-processing behavior.
- Prediction timing metadata.

Latency investigation distinguishes model-processing time
from network, cold-start and infrastructure overhead.

Prediction requests use the loaded in-memory model bundle
rather than loading model artifacts on every request.

## Prediction Persistence

Prediction records are persisted as separate Parquet batches.

Each batch preserves request, prediction and serving-release
lineage.

Persistence failures are exposed through response metadata.

A failed logging operation does not discard an otherwise
successful prediction response.

Structured technical logs avoid including customer records
or individual prediction scores.

Persistence across API container recreation has been verified
locally. Verification against a real GCS bucket remains open.

## Model and Business Quality

Statistical degradation and economic decision quality are
evaluated separately from application availability.

Relevant evidence includes:

- Delayed-label availability.
- Classification performance.
- Feature drift.
- Class balance and sample counts.
- Retention-action distribution.
- Expected and simulated business outcomes.

A degradation signal can initiate candidate training without
automatically replacing the Champion.

Promotion remains subject to recent-production evaluation
and reference-validation safety gates.

See [Retraining Policy](retraining-policy.md).

## Lifecycle Notifications

Training and deployment lifecycle events are recorded in
structured application logs.

Optional webhook delivery supports notifications for:

- Pipeline failure.
- Candidate rejection.
- Challenger registration without promotion.
- Successful Champion promotion.
- Successful serving-release publication.

Notification delivery failures can be configured not to
invalidate an otherwise successful model lifecycle.

Automatic notification retries are not implemented.

## Recovery Verification

Incident resolution requires appropriate verification of:

- Application liveness and serving readiness.
- Successful representative predictions.
- Active release identity and model lineage.
- Availability of affected dependencies.
- Recovery of affected monitoring signals.
- Consistency of infrastructure and deployment state.

The platform provides semantic prediction verification in
addition to service-level readiness checks.

![Semantic serving verification](images/classification-production-verification.png)

## Operational Boundaries

The project demonstrates operational safeguards in a
reproducible local environment and a verified Google Cloud
deployment.

The incident-response procedures are operator-driven.

The current implementation does not establish:

- Fully autonomous incident remediation.
- Continuous production service availability.
- Contractual service-level guarantees.
- Tested disaster recovery for every managed dependency.
- Enterprise-wide incident escalation and audit processes.

These requirements depend on the target customer environment
and operational responsibilities.

## Related Documentation

- [System Architecture](architecture.md)
- [Local Development](local-development.md)
- [Google Cloud Deployment](cloud-architecture.md)
- [Serving Releases](serving-releases.md)
- [Retraining Policy](retraining-policy.md)
- [Monitoring, SLOs and Alerting](monitoring-and-slos.md)
