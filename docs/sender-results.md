# Unseen-sender results

Reproduce with `uv run python -m tracer.senders`.

Labels reflect who sent the money, so a model could score well by memorizing
senders. A "sender" here is a group of wallets linked by being spent from together
in one transaction, which usually means one owner.

## Does the model memorize senders? (steps 1-34)

Labeled transactions are held out in 5 folds, 3 times over. With random folds a
sender can be in both training and test. With sender folds it never is.

| Model | Sender may be seen | Sender unseen | Drop in PR-AUC |
|---|---|---|---|
| Random forest | 0.990 | 0.881 | 0.109 [0.027, 0.193] |
| XGBoost | 0.993 | 0.894 | 0.099 [0.022, 0.176] |
| Random forest, without the largest sender | 0.987 | 0.983 | 0.005 [0.002, 0.008] |
| XGBoost, without the largest sender | 0.992 | 0.990 | 0.002 [0.001, 0.003] |

Almost all of the drop comes from one sender with 420 of the 3,462 illicit
transactions, which the model fails to recognize when it has not seen it before.
For everyone else, not having seen the sender barely matters.

## Does it affect the main results? (steps 35-49)

Senders of 2 of 1,083 illicit and 5,368 of 15,263 licit test transactions were seen
in steps 1-34. The control removes as many transactions at random, because removing
licit ones raises PR-AUC by itself.

| Model | All test transactions | Unseen senders only | Random control |
|---|---|---|---|
| Random forest | 0.793 | 0.797 [0.586, 0.904] | 0.814 |
| XGBoost | 0.802 | 0.808 [0.605, 0.911] | 0.823 |

- The main results already test on new illicit senders almost entirely, so they are
  not inflated by recognizing illicit ones.
- Licit senders get a small benefit from being familiar. False alarms are almost
  zero for seen licit senders, against 0.5% (random forest) and 0.7% (XGBoost) for
  unseen ones.

## Limitations

- Wallets with one owner are only linked if they were spent from together. Separate
  wallets of one owner can count as different senders, so some familiarity may remain.
- Mixing services can combine wallets of unrelated people into one "sender".
- Different senders can belong to one operation and behave alike. This test cannot
  separate that from general laundering behaviour.
- The version without the largest sender was added after seeing the first result.
