# Graph model results

Reproduce with `uv run python -m tracer.gnn` (about 17 minutes on a 16 GB Mac that
was short on memory). Same protocol, scoring and 5 seeds as docs/baseline-results.md.

## GraphSAGE alone

| Model | PR-AUC | F1 at 0.5 | Precision@100, labeled only | Precision@100, full queue |
|---|---|---|---|---|
| GraphSAGE | 0.744 [0.531, 0.844] | 0.709 [0.519, 0.789] | 0.424 | 0.186 |
| Random forest | 0.793 [0.591, 0.896] | 0.829 [0.674, 0.904] | 0.440 | 0.244 |
| XGBoost | 0.802 [0.602, 0.899] | 0.809 [0.646, 0.884] | 0.447 | 0.295 |

PR-AUC difference, resampling the same time steps for both models:

- GraphSAGE minus random forest: -0.049 [-0.104, -0.006]
- GraphSAGE minus XGBoost: -0.058 [-0.113, -0.016]

| Model | PR-AUC, 35-42 | PR-AUC, 43-49 | Illicit caught, 35-42 | Illicit caught, 43-49 |
|---|---|---|---|---|
| GraphSAGE | 0.852 | 0.078 | 70.7% | 2.1% |
| Random forest | 0.917 | 0.046 | 85.7% | 1.8% |

## Limitations

- This does not show whether connections help. GraphSAGE and the tree models
  differ in more than their use of the graph. The shuffled and no-connection
  tests answer that.
- The supplied "aggregate" features already summarize neighbours, so the tree
  models see some graph information too.
- The best settings were the largest network tried, so a bigger one might do better.
- GraphSAGE varies more between seeds (PR-AUC 0.707 to 0.771) than the tree models.
