# What the alerts look like

Reproduce with `uv run python -m tracer.cases`. The app shows the 100
highest-scoring transactions in each of steps 35-49: 1,500 alerts. They are leads
for review, not proof of a crime.

The model is XGBoost with neighbour averages, trained on steps 1-34. Its scores
match those tested in [graph-results.md](graph-results.md) (first seed).

## What is in the queue

| Label in the dataset | Alerts |
|---|---|
| Illicit | 422 |
| Licit | 4 |
| Unknown | 1,074 |

Most alerts have no label, so nobody can say whether they are right. The queue
leaves out 661 of the 1,083 known illicit transactions: some because of the limit
of 100 per step, and nearly all of those after step 42 because the model misses them.

## The model mostly finds one shape

87% of alerts, and 98% of those labeled illicit, send everything from **one wallet
to one wallet**, with no change returned. Only about 1% of licit transactions do.
A rule that just flags that shape does well on its own, until it stops working:

| Steps | Rule precision | Rule recall | Rule F1 |
|---|---|---|---|
| 1-34 | 0.70 | 0.64 | 0.67 |
| 35-42 | 0.89 | 0.74 | 0.81 |
| 43-49 | 0.00 | 0.00 | 0.00 |

- **The model still adds something.** Over steps 35-42 its F1 is 0.91.
- **This helps explain the collapse at step 43.** None of the 169 labeled illicit
  transactions from step 43 on has this shape.
- The rule was noticed by looking at test-period alerts, so its test scores are not
  a fair advance test. It was not used to build or tune the model.

## How much can be explained

Each score is split exactly into one part per feature (TreeSHAP), then added up by
topic. Percentiles compare with licit transactions in steps 1-34.

- **28% of the push behind a score comes from readable features**, on average. The
  rest comes from features the dataset's authors anonymized, and the app says so.
- **For 88% of alerts, the strongest single topic is anonymized.** Every alert also
  has at least one readable topic that raised its score, though sometimes slightly.
- Ten "anonymized" features order transactions the same way as a readable one (rank
  correlation above 0.999 on steps 1-34), so they are explained as that feature.
- **Using only readable features costs too much:** PR-AUC falls from 0.814 to about
  0.645, and known illicit transactions in the queue from 422 to about 270. This
  was a one-off check with three seeds and the same settings, not tuned again.
- Reasons say what moved the score, not what caused the crime. Related features
  can share credit between them.

## Can it still be trusted?

The drift alarm was rerun for this model (one seed). It stays quiet in steps 35-42
and fires at step 43. After that, the app marks the model as stale. The alarm needs
confirmed labels, so in real use it would come as late as the labels do.

## Limits

- **No alert's sending wallets were seen in an earlier step.** The 17 illicit
  test transactions whose wallets were seen before all scored below 0.02. Thirteen
  are in steps 48-49, where the model misses nearly everything anyway, so this is a
  hint of a blind spot, not proof.
- The data gives amounts for each transaction but not for each link, so the graph
  can show who paid whom but not how much along each link.
- 624 links involve a transaction left out for missing values and are not shown.
- Dates are only known to the time step.
