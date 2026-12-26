# Retraining results

Reproduce with `uv run python -m tracer.drift`, then `uv run python -m tracer.retraining`.

Steps 35-49 are replayed in order. Every policy starts with the same XGBoost model,
trained on steps 1-34. Before each step it may retrain on all labels that have
arrived. A delay of N means labels for step S are usable from step S + 1 + N. A step
is about two weeks. Results are averages of 5 seeds.

Without retraining, the model catches 87.3% of illicit transactions in steps 35-42
and 3.8% in steps 43-49, a loss of 83.5 points. "Recovered" is the share of that loss
a policy wins back. Brackets are 95% intervals from resampling steps and seeds.

| Policy | Label delay | Retrains | Caught, 43-49 | Precision | PR-AUC | Recovered | Gain in share caught |
|---|---|---|---|---|---|---|---|
| Never | any | 0 | 3.8% | 0.050 | 0.043 | - | - |
| Every step | 0 | 14 | 38.5% | 0.895 | 0.725 | 41.5% | +0.347 [0.074, 0.559] |
| Every step | 1 | 13 | 15.6% | 0.712 | 0.432 | 14.2% | +0.118 [0.011, 0.210] |
| Every step | 2 | 12 | 7.8% | 0.410 | 0.259 | 4.8% | +0.040 [0.004, 0.080] |
| Every step | 4 | 10 | 5.3% | 0.261 | 0.195 | 1.8% | +0.015 [-0.030, 0.089] |
| Every 4 steps | 0 | 3 | 10.2% | 0.538 | 0.328 | 7.7% | +0.064 [0.016, 0.132] |
| Every 4 steps | 1 | 3 | 7.8% | 0.426 | 0.262 | 4.8% | +0.040 [-0.002, 0.105] |
| Every 4 steps | 2 | 3 | 7.6% | 0.255 | 0.182 | 4.5% | +0.038 [-0.001, 0.097] |
| Every 4 steps | 4 | 2 | 7.7% | 0.259 | 0.198 | 4.7% | +0.039 [-0.013, 0.103] |
| Alarm | 0 | 4.0 | 25.3% | 0.700 | 0.539 | 25.8% | +0.215 [0.036, 0.359] |
| Alarm | 1 | 3.4 | 11.8% | 0.246 | 0.220 | 9.6% | +0.080 [0.000, 0.168] |
| Alarm | 2 | 2.8 | 6.7% | 0.119 | 0.143 | 3.5% | +0.030 [0.000, 0.062] |
| Alarm | 4 | 1.8 | 4.5% | 0.068 | 0.112 | 0.9% | +0.007 [-0.008, 0.027] |

Reading:

- Retraining recovers part of the loss, and only when labels arrive quickly.
- With no delay, alarm-triggered retraining recovers more than a fixed schedule for
  similar effort: 25.8% with 4 retrains against 7.7% with 3. Retraining at every
  step recovers the most, 41.5%, with 14.
- The alarm never fired before step 43, so all its retrains came after the shutdown.
- Recovery takes time. With no delay and retraining every step, the share caught is
  20% at step 47, 41% at step 48 and 71% at step 49.

## Limitations

- The headline 25.8% assumes labels for a step are complete before the next step
  begins. With a delay of about two weeks it is 9.6%.
- This is one event with 169 illicit transactions, 56 of them in step 49. Intervals
  are wide, and the policies were not tested against each other directly.
- Every policy starts with labels up to step 34, whatever the delay.
- The cutoff here comes from held-out scores in the training period, unlike the
  baseline's, so the share caught without retraining differs slightly (3.8% vs. 2.0%).
- PR-AUC pools scores from different models within a policy.
- Labels arrive complete here. Real labels would arrive partially, and mostly for
  transactions the model had already flagged.
