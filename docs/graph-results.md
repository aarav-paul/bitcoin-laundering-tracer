# Graph model results

Same protocol and scoring as docs/baseline-results.md, with 5 seeds. All scores
are on labeled transactions in steps 35-49 unless stated otherwise.

## GraphSAGE alone

`uv run python -m tracer.gnn`

| Model | PR-AUC | F1 at 0.5 | Precision@100, labeled only | Precision@100, full queue |
|---|---|---|---|---|
| GraphSAGE | 0.738 [0.528, 0.840] | 0.675 [0.472, 0.760] | 0.426 | 0.175 |
| Random forest | 0.793 [0.591, 0.896] | 0.829 [0.674, 0.904] | 0.440 | 0.244 |
| XGBoost | 0.802 [0.602, 0.899] | 0.809 [0.646, 0.884] | 0.447 | 0.295 |

PR-AUC difference, resampling time steps and seeds:

- GraphSAGE minus random forest: -0.056 [-0.117, -0.007]
- GraphSAGE minus XGBoost: -0.064 [-0.130, -0.017]

An earlier run with different random draws gave PR-AUC 0.744 and F1 0.709. The
ranking was stable, but F1 was not: the cutoff chosen in tuning moved from 0.444
to 0.973. Compare graph models on PR-AUC rather than F1.

## Do the connections help?

`uv run python -m tracer.connections`

The same model with real links, links shuffled within each time step (every
transaction keeps its number of links), and no links. Each version was tuned
separately. "Own" removes the 72 supplied aggregate features and the two link
counts, which are themselves computed from the graph.

| Features | Connections | PR-AUC | Seed std | PR-AUC, 35-42 | PR-AUC, 43-49 |
|---|---|---|---|---|---|
| All | Real | 0.737 [0.525, 0.839] | 0.006 | 0.844 | 0.077 |
| All | Shuffled | 0.509 [0.266, 0.669] | 0.023 | 0.613 | 0.048 |
| All | None | 0.652 [0.416, 0.778] | 0.030 | 0.767 | 0.061 |
| Own | Real | 0.730 [0.479, 0.839] | 0.022 | 0.861 | 0.047 |
| Own | Shuffled | 0.698 [0.457, 0.830] | 0.019 | 0.842 | 0.033 |
| Own | None | 0.553 [0.274, 0.767] | 0.090 | 0.708 | 0.032 |

| PR-AUC difference | All features | Own features |
|---|---|---|
| Real minus none | +0.085 [0.029, 0.163] | +0.177 [0.017, 0.372] |
| Real minus shuffled | +0.228 [0.142, 0.316] | +0.031 [-0.014, 0.076] |
| Shuffled minus none | -0.143 [-0.195, -0.085] | +0.146 [0.005, 0.326] |

Reading:

- Real links improve this neural network compared with no links.
- With own features only, random links help almost as much as real ones. Most of
  that gain therefore can't be credited to who is connected to whom. We have not
  tested why random links help.
- The published finding that random graphs beat the real one was not reproduced:
  real links scored higher on average in both feature sets, although the
  own-feature gap is within its interval of zero.
- With links or without, no version beat the tree models or held up after step 43.

## Limitations

- The own-features, no-links version is unstable: its seeds range from 0.473 to
  0.727, so the size of its gaps is uncertain.
- The connection test tried 4 settings per version, all with 128 hidden units.
  The best ones were often the largest tried, so a bigger network might do better.
- Only GraphSAGE was tested. Other graph models could use the links differently.
