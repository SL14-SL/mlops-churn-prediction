
# Testing and Evaluation

[Back to project overview](../README.md)

## Purpose

Evaluation covers the complete classification and decisioning
lifecycle rather than predictive accuracy alone.

The project evaluates:

- Software correctness.
- Data and feature validation.
- Classification performance.
- Business decision behavior.
- Guarded model promotion.
- Serving-release integrity.
- Monitoring and delayed-label processing.
- Local and cloud deployment reliability.

## Classification Evaluation

MLflow records experiment parameters, metrics, artifacts,
and model lineage.

Classification metrics include, where applicable:

| Metric | Evaluation Perspective |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Reliability of positive classifications |
| Recall | Coverage of actual positive observations |
| F1 score | Balance between precision and recall |
| ROC AUC | Discrimination across classification thresholds |
| Brier score | Quality of predicted probabilities |
| Business-value metrics | Economic evaluation under configured policy assumptions |

Dataset versions, configuration hashes, registered model
versions, and Git commits support reproducible evaluation.

## Champion and Challenger Evaluation

Recent labeled production data is the primary promotion
dataset when sufficient evidence is available.

The candidate must satisfy:

- Configurable business-value improvement.
- F1 non-regression.
- Recall non-regression.
- ROC AUC non-regression.
- Brier-score non-regression.

A separate reference-validation evaluation protects against
excessive degradation on the original data distribution.

Forced candidate training does not bypass promotion gates.

Training, promotion, serving-release publication, and
deployment verification remain distinct lifecycle decisions.

See [Retraining Policy](retraining-policy.md).

## Controlled Retraining Experiments

### Experimental Design

The retraining workflow is evaluated through two controlled
local experiments.

Both branches within each experiment receive the same ordered
customer observations and effective ground-truth labels.

| Branch | Behavior |
|---|---|
| Static | Retains the initial model |
| Adaptive | Evaluates and executes guarded automatic retraining |

The intended experimental difference is whether automatic
retraining is enabled.

The adaptive branch can train a candidate without promoting it.

Both experiments run against the local Docker Compose stack,
allowing reset and replay without cloud infrastructure costs.

### Evaluation Metrics

Classification performance is shown as rolling F1 over the
latest 150 released labels.

Business impact is expressed as cumulative simulated profit
difference between the adaptive and static branches.

The comparison additionally records retraining and successful
Champion promotion events.

These event types are distinct because a completed training
run does not necessarily replace the active model.

## Controlled Concept Drift

This experiment preserves the original Telco customer features
and applies a documented synthetic target-label shift within
a defined customer cohort.

Every modified label is recorded in a separate audit artifact.

The static and adaptive branches receive identical effective
labels and customer sequences.

![Controlled concept drift with and without adaptive retraining](images/churn_concept_drift_comparison.png)

The recorded experiment demonstrates adaptation through
successful guarded model promotion.

The adaptive model does not need to outperform the static
model in every individual evaluation window.

Promotion is evaluated using recent production evidence,
simulated business value, and reference-distribution safety
constraints.

## Customer-cohort Shift

The complementary experiment changes the composition of
incoming customers.

Original customer features and ground-truth labels remain
unchanged.

No synthetic feature or target values are introduced.

![Controlled customer-cohort shift and retraining evaluation](images/churn_cohort_shift_comparison.png)

The experiment evaluates whether a change in customer
composition justifies model replacement.

The recorded outcome demonstrates that candidate training
can complete without promotion.

A composition shift or a successful training run does not
automatically establish that the current Champion should
be replaced.

## Experiment Interpretation

Together, the controlled experiments demonstrate two intended
outcomes of guarded model lifecycle management:

- Adapt when recent evidence supports candidate promotion.
- Retain the current Champion when replacement is not justified.

The results demonstrate lifecycle and decision-policy behavior
under controlled experimental conditions.

They do not establish performance across every possible
production distribution or observed commercial retention impact.

## Reproducibility

After starting the local stack and bootstrapping the initial
Champion, reproduce the customer-cohort shift experiment:

```bash
make churn-retraining-comparison
make churn-cohort-shift-comparison-plot
```

Reproduce the audited concept-drift experiment:

```bash
make churn-concept-drift-comparison
make churn-concept-drift-comparison-plot
```

Generated experiment artifacts are stored below:

```text
results/churn_retraining_comparison/
```

Artifacts include, where applicable:

- Experiment manifests.
- Input and dataset hashes.
- Archived monitoring tables.
- Label-modification audit records.
- Retraining and promotion outcomes.
- Comparison summaries.
- Generated figures.

The matching archived summary and audit artifacts are the
authoritative source for run-specific counts and metrics.

See [Local Development](local-development.md) for setup
and additional execution instructions.

## Automated Software Verification

The automated test suite covers the application and its
supporting lifecycle components.

Key verification areas include:

| Area | Verification Focus |
|---|---|
| Data processing | Validation, feature construction and dataset lineage |
| Model lifecycle | Training, evaluation and registration |
| Decision policy | Retention decisions and configured constraints |
| Serving releases | Manifest validation, checksums and artifact paths |
| API serving | Prediction contracts and active serving state |
| Release activation | Failed reload preserving the previous bundle |
| Deployment | Semantic probes and rollback behavior |
| Monitoring | Prediction lineage and delayed-label processing |
| Retraining | Evidence gates, cooldown and deduplication |

Run the local quality checks:

```bash
make check
```

This runs Ruff, the unit and integration test suite,
and Docker Compose configuration validation.

Cloud infrastructure definitions can be validated separately:

```bash
make terraform-validate
```

## Continuous Integration

GitHub Actions separates continuous verification from
manually triggered cloud deployments.

The verification workflows include:

| Workflow | Responsibility |
|---|---|
| `main.yml` | Linting, tests and API container smoke tests |
| `security.yml` | Dependency auditing and repository/container vulnerability scanning |
| `terraform.yml` | Terraform formatting and module validation |

![Successful continuous integration workflow](images/classification-github-actions-ci.png)

![Successful security verification workflows](images/classification-github-actions-security.png)

The workflow badges in the project README report the
corresponding main-branch workflow status.

## Local Operational Verification

The local Docker Compose environment demonstrates:

- Initial Champion bootstrap.
- Validated serving-release activation.
- Authenticated prediction requests.
- Prediction-batch persistence.
- Prediction persistence across API container recreation.
- Delayed-label performance monitoring.
- Controlled retraining and model promotion.
- Application health and service-level monitoring.

The Streamlit dashboard presents the model and business
monitoring results.

![Local model-performance and lifecycle monitoring](images/classification-model-performance-trend.png)

The Grafana dashboards independently expose application
availability, latency, request traffic, and server errors.

See [Monitoring, SLOs and Alerting](monitoring-and-slos.md).

## Cloud Deployment Verification

The Google Cloud demonstration was successfully verified
on 6 October 2026.

| Validation | Recorded Result |
|---|---|
| Terraform-managed cloud deployment | Passed |
| Private MLflow access | Passed |
| Production Champion bootstrap | Passed |
| Serving-release lineage verification | Passed |
| Semantic prediction verification | Passed |
| Application revision rollback | Passed |
| Controlled infrastructure teardown | Passed |

![Successful production serving verification](images/classification-production-verification.png)

The cloud resources were subsequently destroyed.

See [Google Cloud Architecture and Deployment](cloud-architecture.md)
for managed infrastructure, verification, rollback, and
teardown evidence.

## Evaluation Boundaries

The reference dataset is used to demonstrate reusable
classification and decisioning lifecycle mechanisms.

Business outcomes are simulated using configured customer
values, intervention costs, and intervention-uplift assumptions.

The concept-drift experiment introduces an explicitly
documented synthetic label modification.

The customer-cohort experiment retains original features
and labels.

The recorded evaluations do not establish:

- Observed causal retention effects.
- Actual commercial profit improvement.
- Generalization to every customer dataset.
- Continuous production availability.
- Enterprise-scale sustained-load performance.
- Tested disaster recovery for all cloud dependencies.

Prediction persistence has been verified locally.
Persistence against a real GCS bucket remains to be verified
during a subsequent cloud deployment.

## Related Documentation

- [System Architecture](architecture.md)
- [Business Decision Policy](decision-policy.md)
- [Local Development](local-development.md)
- [Retraining Policy](retraining-policy.md)
- [Serving Releases](serving-releases.md)
- [Monitoring, SLOs and Alerting](monitoring-and-slos.md)
- [Google Cloud Architecture and Deployment](cloud-architecture.md)
