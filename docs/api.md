
# Prediction and Decision API

[Back to project overview](../README.md)

## Purpose

The FastAPI application exposes classification predictions,
cost-aware retention recommendations, customer prioritization,
campaign simulation, and controlled serving operations.

The API uses a validated serving bundle containing the exact model
version, feature schema, decision threshold, and lineage metadata.

## API Overview

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/livez` | Application process liveness |
| GET | `/readyz` | Serving-bundle readiness and lineage |
| GET | `/health` | Application and active model status |
| GET | `/metrics` | Prometheus metrics |
| POST | `/predict` | Churn prediction and retention recommendation |
| POST | `/prioritize` | Rank customers by decision value |
| POST | `/prioritize/export` | Export prioritized customers |
| POST | `/campaign/simulate` | Simulate retention campaign outcomes |
| POST | `/explain` | Explain an individual prediction |
| POST | `/admin/reload-model` | Reload the active serving release |
| POST | `/admin/rollback-serving-release` | Restore a previous validated release |

Interactive OpenAPI documentation is available at:

http://localhost:8000/docs

![FastAPI interactive OpenAPI documentation](images/classification-swagger-ui.png)

The screenshot was captured during the verified Google Cloud
demonstration. The local API exposes the same route groups.

## Authentication

Protected application endpoints require an API key supplied through
the `X-API-KEY` request header.

The API key is configured through the runtime environment and must
not be committed to version control.

Google Cloud deployments can additionally enforce Cloud Run IAM
authentication.

See [Google Cloud Architecture and Deployment](cloud-architecture.md)
for cloud-specific access boundaries.

## Prediction Processing

```mermaid
flowchart TD
    A["Authenticated Request"] --> B["Request and Data Validation"]
    B --> C["Feature Engineering"]
    C --> D["Feature-schema Alignment"]
    D --> E["Model Inference"]
    E --> F["Churn Probability"]
    F --> G["Business Decision Policy"]
    G --> H["Prediction Response"]
    G --> I["Prediction Batch Persistence"]

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF

    class A,I infrastructure
    class B,C,D,E,F,G automation
    class H success

    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

The API supports single and batch predictions.

Customer identifiers are preserved for decision responses and
monitoring lineage but are not used as predictive model features.

Model inference uses the active in-memory serving bundle rather than
loading MLflow artifacts for each request.

## Example Prediction Response

The following example illustrates the prediction and decision
response structure. It is intentionally abridged.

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
    "model_name": "churn-prediction-model",
    "serving_alias": "champion",
    "release_id": "release-...",
    "model_version": "1"
  }
}
```

The retention recommendation is calculated by the downstream
business decision policy.

See [Business Decision Policy](decision-policy.md).

## Customer Prioritization

The prioritization endpoints rank customers according to the
configured business decision policy.

Batch-level selection incorporates expected intervention value
and configured campaign constraints.

The export endpoint makes prioritized customer results available
for downstream processing.

Recommendations do not automatically execute retention actions.

## Campaign Simulation

The campaign simulation endpoint evaluates potential retention
outcomes using configured customer values, intervention costs,
and assumed intervention uplift.

Simulation results support comparison of retention strategies.

They do not represent measured revenue or causal treatment effects.

## Prediction Explanations

The explanation endpoint provides individual prediction
explanations.

Model explanations describe the predictive model's behavior.
They do not establish causal relationships between customer
attributes and churn outcomes.

## Prediction Persistence and Lineage

Each prediction request is persisted as a separate Parquet batch.

Persisted prediction records include:

- Prediction identifiers.
- Request identifiers.
- Serving-release lineage.
- Model predictions and decision information.
- Information required for subsequent delayed-label evaluation.

Prediction persistence status is exposed in response metadata:

| Status | Meaning |
|---|---|
| `persisted` | Prediction batch was successfully written |
| `failed` | Prediction persistence failed |

A persistence failure does not discard an otherwise successful
prediction response.

Structured stdout events contain technical metadata rather than
customer records or individual prediction scores.

Persistence across API container recreation has been verified
locally. Verification against an actual GCS bucket remains open.

## Serving Operations

Administrative endpoints support controlled serving-bundle
activation and rollback.

A candidate bundle is loaded and validated completely before
replacing the active in-memory serving state.

Failed reloads preserve the previous working bundle.

Model rollback changes the active serving release without
rebuilding the application image.

See [Serving Releases](serving-releases.md) for the publication,
validation, activation, and rollback lifecycle.

## Local API Verification

After starting the local stack and bootstrapping the first
Champion:

```bash
curl -fsS http://localhost:8000/livez | jq .
curl -fsS http://localhost:8000/readyz | jq .
curl -fsS http://localhost:8000/health | jq .

make predict-test
make test-serving-e2e
```

Readiness verification checks the active serving state rather
than application process availability alone.

See [Local Development](local-development.md) for setup
and reproducible demonstration instructions.

## Scope

The API demonstrates controlled classification inference and
business decision support.

Customer-specific integrations require appropriate input
contracts, authentication, authorization, privacy controls,
and downstream execution policies.

The reference application does not send emails, issue
discounts, or execute live retention campaigns.

## Related Documentation

- [System Architecture](architecture.md)
- [Business Decision Policy](decision-policy.md)
- [Serving Releases](serving-releases.md)
- [Local Development](local-development.md)
- [Monitoring, SLOs and Alerting](monitoring-and-slos.md)
- [Operational Reliability](operational-reliability.md)
