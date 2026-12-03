
# Business Decision Policy

[Back to project overview](../README.md)

## Purpose

A classification probability alone does not determine the most
valuable business action.

The decision policy separates predictive model output from
the economic evaluation of possible interventions.

Customer churn and retention recommendations serve as the
reference application.

The underlying decision architecture can be adapted to other
classification-based business scenarios.

## Prediction and Decision Separation

```mermaid
flowchart TD
    A["Customer Features"] --> B["Classification Model"]
    B --> C["Churn Probability"]

    D["Customer-value Estimate"] --> E["Expected-value Evaluation"]
    F["Intervention Costs and Uplift"] --> E
    C --> E

    E --> G["Candidate Retention Actions"]
    H["Campaign Budget and Constraints"] --> I["Action Selection"]
    G --> I

    I --> J["Offer Discount"]
    I --> K["Send Email"]
    I --> L["No Action"]

    classDef infrastructure fill:#E8F0ED,stroke:#8BA99E,color:#123B35
    classDef automation fill:#D8F3E8,stroke:#00866E,color:#123B35
    classDef success fill:#00866E,stroke:#006B58,color:#FFFFFF

    class A,D,F,H infrastructure
    class B,C,E,G,I automation
    class J,K,L success

    linkStyle default stroke:#8BA99E,stroke-width:1.5px
```

The model estimates churn probability.

The downstream policy evaluates possible interventions using
economic assumptions and configured constraints.

## Decision Inputs

| Input | Purpose |
|---|---|
| Churn probability | Estimated likelihood of customer churn |
| Customer value | Estimated economic value of retaining the customer |
| Intervention cost | Cost associated with a retention action |
| Intervention uplift | Assumed effectiveness of the intervention |
| Campaign budget | Limits available intervention expenditure |
| Discount constraints | Restrict discount selection |
| Minimum expected profit | Supports offline policy-sensitivity analysis |

Customer-specific configurations can change the decision policy
without requiring a different predictive model architecture.

## Supported Recommendations

| Action | Meaning |
|---|---|
| `offer_discount` | Recommend a discount-based retention intervention |
| `send_email` | Recommend a contact-based retention intervention |
| `no_action` | Do not recommend an intervention |

Recommendations are returned by the decision service.

The reference implementation does not execute the recommended
actions automatically.

## Expected-value Decisioning

The policy combines predicted churn risk, customer value,
intervention cost, and assumed intervention uplift.

An intervention is not necessarily valuable simply because
a customer's predicted churn probability is high.

A customer with lower churn risk but higher economic value
may represent a more valuable retention opportunity.

Similarly, intervention costs can make an otherwise attractive
customer unsuitable for a particular action.

Batch prioritization evaluates recommendations under the
configured policy and campaign constraints.

## Example Policy Configuration

The following example illustrates available policy parameters:

```yaml
customer_value: 100
cost_discount: 10
cost_contact: 2
discount_uplift: 0.3
contact_uplift: 0.1
max_discount_budget: 20
max_discount_rate: 0.2
```

These values are illustrative configuration assumptions.

They do not establish actual customer values, intervention
effectiveness, or commercially optimal thresholds.

The active environment configuration and implementation are
authoritative.

## Churn Risk and Retention Actions

![Churn probability distribution and retention recommendations](images/classification-churn-probability-distribution-retention-actions.png)

The dashboard visualizes the relationship between predicted
churn probabilities and selected retention actions.

The active classification threshold and downstream decision
policy serve different purposes.

A classification threshold determines the model's binary
classification decision, while intervention selection also
incorporates economic information and constraints.

## Budget-aware Prioritization

Campaign resources are limited.

The batch decision policy prioritizes valuable interventions
subject to configured discount and budget restrictions.

This allows customer selection to reflect economic objectives
rather than churn probability alone.

The prioritization API exposes the selected recommendations
for further processing or export.

See [Prediction and Decision API](api.md).

## Offline Policy Analysis

The business-policy view evaluates the sensitivity of
retention decisions to economic assumptions.

![Business decision policy and uplift sensitivity analysis](images/classification-business-policy-analysis.png)

The analysis demonstrates how increasing the minimum expected
profit required per action changes:

- Selected action volume.
- Simulated portfolio profit.
- The economic attractiveness of different policy settings.

Offline minimum-profit filtering is a scenario comparison.

It should not be interpreted as a universally optimal production
policy or evidence of actual campaign revenue.

## Business Monitoring

The monitoring layer separates prediction activity from
outcomes that require released ground-truth labels.

Prediction and decision monitoring includes:

- Churn-risk distribution.
- Retention-action distribution.
- Prediction volume.
- Active classification threshold.

Label-dependent business monitoring includes:

- Expected net profit.
- Simulated gross saved value.
- Intervention costs.
- Label-based simulated net profit.
- Expected and simulated profit per labeled action.

The simulated outcome relationship is:

```text
simulated gross saved value - intervention costs = simulated net profit
```

See [Monitoring, SLOs and Alerting](monitoring-and-slos.md).

## Business Value in Model Promotion

Candidate model evaluation considers business-value improvement
in addition to classification quality.

When recent labeled production evidence is available, promotion
requires configurable business-value improvement and
statistical non-regression.

Reference-validation safety gates additionally protect against
excessive degradation on the original data distribution.

A candidate with higher simulated business value is not
automatically promoted.

See [Retraining Policy](retraining-policy.md).

## Interpretation and Limitations

The business outcomes demonstrated in this repository are
simulated using configured customer values, intervention costs,
and assumed uplift.

The implementation does not estimate causal treatment effects
from randomized retention experiments.

Customer-specific adoption requires validation of:

- Customer-value definitions.
- Intervention costs.
- Intervention effectiveness assumptions.
- Campaign constraints.
- Business objectives.
- Actual outcomes following executed interventions.

Measured commercial impact requires appropriate evaluation
of real intervention outcomes.

## Related Documentation

- [Prediction and Decision API](api.md)
- [Evaluation](evaluation.md)
- [Retraining Policy](retraining-policy.md)
- [Monitoring, SLOs and Alerting](monitoring-and-slos.md)
