# Baseline results

Reproduce with `uv run python -m tracer.baselines`. Full numbers: `results/*.json`.

Settings and the F1 cutoff were chosen on steps 30-34. Models were then retrained
on steps 1-34 and scored on steps 35-49. Brackets are 95% intervals from
resampling whole time steps. Random forest and XGBoost are averages of 5 seeds;
logistic regression has no randomness, so it was run once.

| Model | PR-AUC | F1 at 0.5 | F1 at tuned cutoff | Precision@100, labeled only | Precision@100, full queue |
|---|---|---|---|---|---|
| Logistic regression | 0.299 [0.157, 0.406] | 0.515 [0.323, 0.620] | 0.488 [0.288, 0.605] | 0.237 | 0.011 |
| Random forest | 0.793 [0.591, 0.896] | 0.829 [0.674, 0.904] | 0.821 [0.663, 0.898] | 0.440 | 0.244 |
| XGBoost | 0.802 [0.602, 0.899] | 0.809 [0.646, 0.884] | 0.812 [0.651, 0.886] | 0.447 | 0.295 |

A perfect model would score 0.549 on precision@100. The full queue also ranks
unlabeled transactions and counts them as misses, so it is a lower bound.

## Before and after the step 43 shutdown

| Model | PR-AUC, 35-42 | PR-AUC, 43-49 | Illicit caught, 35-42 | Illicit caught, 43-49 |
|---|---|---|---|---|
| Random forest | 0.917 | 0.046 | 85.7% | 1.8% |
| XGBoost | 0.920 | 0.043 | 86.1% | 2.0% |

"Caught" means scored above the tuned cutoff. Illicit transactions are 9.4% of
labeled ones in steps 35-42 and 2.6% in steps 43-49. PR-AUC falls with that rate,
so part of its drop is expected, but the share caught does not depend on it.

## Limitations

- 965 transactions with missing values are left out. Keeping them changes random
  forest and XGBoost scores by 0.003 or less.
- The original features were scaled by the dataset's authors using all 49 steps.
- The logistic regression grid was widened once after its test score had been
  seen, because the best value was at the edge of the grid. Tuning PR-AUC rose
  (0.632 to 0.836) while test PR-AUC fell (0.370 to 0.299). The best value is at
  the edge again; it was left there rather than keep adjusting.
- Most labeled test transactions are licit and most transactions are unlabeled,
  so results on labeled data may not hold for the full queue.
