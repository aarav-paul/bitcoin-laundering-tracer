# Data notes

Measured from the downloaded files. Reproduce with `uv run python -m tracer.explore`.
Classes: 1 illicit, 2 licit, 3 unknown.

| Period | Steps | Illicit | Licit | Unknown |
|---|---|---|---|---|
| Train | 1-29 | 2,871 | 23,510 | 94,423 |
| Tune | 30-34 | 591 | 2,922 | 11,948 |
| Test | 35-49 | 1,083 | 15,587 | 50,834 |

- **Illicit labels collapse after step 42:** 239 at step 42, then 24, 24, 5, 2,
  22, 36 and 56. Per-step scores there will be very noisy.
- **Precision in the top 100 has a ceiling.** Counting only known-illicit
  transactions as hits, a perfect model averages 0.549 over the test steps, and
  0.02 at step 46. Report the ceiling next to the score.
- **Missing values reveal the label.** 965 transactions lack all 17 readable
  features and any wallet links. 519 are licit, 446 unknown and none illicit, so
  a model could learn "missing means licit".
- **The 165 original features were scaled using all 49 steps.** Their means are
  zero over the full dataset but not over steps 1-34, so future data influenced
  the scaling. Per-feature scaling doesn't change the ordering that tree splits
  use, but it matters for logistic regression, GNNs and drift detection.
- **Sender overlap is lopsided.** Of labeled test transactions with wallet links,
  2 of 1,083 illicit ones have a sender wallet seen before step 35, against
  4,425 of 15,263 licit ones. This is per wallet: one actor can own many wallets.
- **One wallet sent 420 illicit transactions**, all in steps 23-32. The next
  highest sent 13.
- **No edge crosses a time step.** Links across time must go through wallets.

## Decisions

- **Transactions with missing values are left out** of training and scoring
  (965 of 203,769, none illicit). The report must say so, and include a side
  check with them kept in. Published results may include them, so comparisons
  are not exact.
