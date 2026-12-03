# Serving Releases

## Why a Serving Release Exists

A churn classifier depends on more than model weights. Correct decisions also
require the matching feature schema, decision threshold, preprocessing contract
and lineage metadata.

MLflow and the serving-release repository have separate responsibilities.
MLflow stores training lineage and registered model versions. In production,
Terraform provisions its private Cloud Run service, persistent Cloud SQL
metadata database and GCS artifact store. A serving release binds
one exact numeric model version to the matching feature schema, decision
threshold and semantic prediction probe.

Loading these values independently can create a mixed serving state. A serving
release binds the required components into one immutable, validated unit.

## Release Contents

| Object | Purpose |
|---|---|
| `serving_manifest.json` | Release identity, model metadata and artifact references |
| `feature_schema.json` | Exact feature columns, order and dtypes expected by the model |
| `prediction_probe.json` | Representative semantic verification request |



The manifest records:

- schema version and release ID;
- UTC creation time;
- exact model name, numeric version and MLflow run ID;
- immutable numeric model URI;
- model type;
- decision threshold;
- dataset version;
- configuration hash;
- Git commit when available from the runtime environment or repository;
- artifact paths and SHA-256 checksums.

The model itself remains an MLflow artifact. The release references the exact
numeric registry version rather than relying on a mutable alias during load.

### Model artifact lineage

Candidate evaluation and production registration produce explicit MLflow run
and model lineage. Only an accepted model is registered and assigned the
production `champion` alias.

The private MLflow service stores experiment, run, model-version and alias
metadata in its persistent database. Corresponding model artifacts must remain
available through its configured durable artifact store.

A serving manifest records the exact numeric model version and run ID selected
for the release. Runtime loading therefore does not depend on later changes to
the mutable `champion` alias.

<p align="center">
  <img src="images/classification-mlflow-model-registry.png" width="100%" alt="Local model registry and Champion alias">
</p>

This registry screenshot is from the local experiment stack. Production
verification independently checks the model version referenced by the GCS
serving manifest.

## Implementation Ownership

| Module | Responsibility |
|---|---|
| `src/mlops_churn_prediction/inference/releases/manifest.py` | Manifest and artifact-reference models |
| `src/mlops_churn_prediction/inference/releases/storage.py` | Release paths and storage operations |
| `src/mlops_churn_prediction/inference/releases/repository.py` | Manifest, release and active-pointer loading |
| `src/mlops_churn_prediction/inference/releases/publisher.py` | Complete publication and activation |
| `src/mlops_churn_prediction/inference/model_manager.py` | Model and release loading into a bundle |
| `src/mlops_churn_prediction/inference/serving_bundle.py` | Bundle contract and validation |
| `src/mlops_churn_prediction/api/app.py` | Process-local activation and administrative endpoints |
| `flows/deployment_flow.py` | Reload, verification and rollback orchestration |

## Publication Flow


```mermaid
flowchart TD
    A["Candidate Accepted"] --> B["Register Numeric Model Version"]
    B --> C["Write Release Artifacts"]
    C --> D["Calculate Checksums"]
    D --> E["Write Manifest"]
    E --> F["Validate Complete Release"]
    F --> G["Activate Pointer"]
    G --> H["Reload API"]
    H --> I["Verify Readiness and Prediction"]

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF

    class A,B infrastructure
    class C,D,E,F,G,H automation
    class I success

    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```


Publication validates the full release before updating the active pointer. A
failed publication leaves the previous pointer unchanged.

## Atomic API Reload

Reload follows a load-before-swap sequence:

1. resolve the active release ID;
2. load and validate the manifest;
3. validate artifact paths and checksums;
4. load the exact MLflow model version;
5. load the feature schema and decision threshold;
6. construct and validate the candidate `ServingBundle`;
7. replace the active in-memory bundle in one step.

An exception before the final step leaves the previous bundle active.

## Path and Checksum Protection

Artifact references must be relative and remain below the release root. Parent
traversal and absolute paths are rejected. Every referenced artifact is checked
against the SHA-256 value in the manifest.

These controls detect incomplete uploads, accidental modification and unsafe
paths before activation.

## Semantic Prediction Probe

The release includes a request representative of real churn inference. The
probe exercises:

- request validation;
- runtime data-quality checks;
- feature processing and schema alignment;
- model execution;
- probability and decision postprocessing.

Successful verification requires:

- HTTP 200;
- expected release ID;
- expected model version and run ID;
- expected number of predictions;
- finite churn probabilities between zero and one;
- structurally valid decision output.

Probe requests use a dedicated request context so they can be excluded from
normal prediction-history monitoring.

## Rollback

Deployment records the previously active release before activating a new one.
If reload or verification fails:

1. restore the previous active pointer;
2. reload the API;
3. verify that the previous bundle is ready;
4. report the new deployment as failed and rolled back.

Rollback changes a pointer. It does not rebuild the container or modify either
immutable release.

## Manual Operations

Inspect readiness and the current release:

```bash
curl -fsS http://localhost:8000/readyz | jq .
jq . models/active_serving_release.json
```

List local releases:

```bash
find models/serving_releases -mindepth 1 -maxdepth 1 -type d | sort
```

Reload the selected active release:

```bash
curl -fsS -X POST \
  -H "X-API-KEY: ${API_KEY}" \
  http://localhost:8000/admin/reload-model \
  | jq .
```

Roll back to a known release:

```bash
curl -fsS -X POST \
  -H "Content-Type: application/json" \
  -H "X-API-KEY: ${API_KEY}" \
  -d '{"release_id":"<previous-release-id>"}' \
  http://localhost:8000/admin/rollback-serving-release \
  | jq .
```

After activation or rollback, verify `/readyz`, `/health`,
and a representative prediction.

Production serving operations additionally require
environment-specific authentication and verification.

## Cloud Run Revision Rollback

`rollback.yml` routes 100% of API traffic to a selected application revision
and checks `/readyz`. It does not change the active GCS model-release pointer.
Use `make verify-prod` afterwards to verify the release identity and semantic
prediction path. The recorded rollback below succeeded on 6 October 2026;
the demonstration infrastructure was later destroyed.

<p align="center">
  <img src="images/classification-github-actions-rollback.png" width="100%" alt="Cloud Run revision rollback with traffic and readiness verification">
</p>

<p align="center">
  <img src="images/classification-production-verification.png" width="100%" alt="Production release and semantic prediction verification">
</p>

## Immutability Rules

- Never edit a published release in place.
- Never reuse a release ID.
- Publish corrected artifacts as a new release.
- Keep the active pointer small and replace it atomically.
- Use a numeric model version in the final model URI.
- Retain enough historical releases for rollback.
- Never use the mutable Champion alias as the only release identity.

## Test Coverage

Tests cover:

- manifest and bundle validation;
- serialization and required lineage;
- publication and active-manifest loading;
- checksum failures;
- failed publication preserving the active release;
- path containment;
- missing-release rejection;
- failed API reload preserving the previous bundle;
- semantic prediction-probe behavior;
- deployment rollback behavior.

## Related Documentation

- [Architecture](architecture.md)
- [Google Cloud Architecture and Deployment](cloud-architecture.md)
- [Monitoring and SLOs](monitoring-and-slos.md)
- [Operational Reliability](operational-reliability.md)
