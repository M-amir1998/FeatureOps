# ADR 0008: Model release is a manual decision after automated gates

Status: accepted, implemented in milestone 8.

## Context

Automatic retraining and promotion on a drift alert can ship a worse model
silently. Feature drift is not evidence that the relationship between
features and labels changed, and labels arrive late.

## Decision

Six automated gates must pass before promotion:

1. artifact integrity;
2. feature compatibility;
3. a passed leakage audit;
4. offline/online parity;
5. a validation metric above the dummy baseline;
6. an inference smoke test.

Promotion itself is an explicit command (`featureops model promote`). It is
recorded as a compare-and-set of the deployment pointer, with a reason, in
the audit log. Monitoring alerts never trigger retraining or promotion.

## Consequences

- A person decides, with the gate results and monitoring reports in hand.
- Reaction to real concept drift is slower. That is accepted, because the
  platform cannot tell feature drift from concept drift without labels.
