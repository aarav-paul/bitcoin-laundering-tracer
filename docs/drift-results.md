# Drift alarm results

Reproduce with `uv run python -m tracer.drift`.

An XGBoost model trained on steps 1-34 is left unchanged while steps 35-49
arrive. Each step is compared with the training period. An alarm fires when a
signal goes above its highest value in a rehearsal on steps 15-34, which used
models trained up to steps 14 and 24. The rule was fixed before any test-period
signal was looked at, and was not adjusted afterwards.

| Signal | Needs labels | False alarms, 35-42 | First alarm from step 43 |
|---|---|---|---|
| Input shift | No | 1 (step 37) | Step 46 |
| Score shift | No | 0 | Never |
| Change in alert share | No | 0 | Never |
| Share of illicit missed | Yes | 0 | Step 43 |

All 5 seeds gave the results in this table.

- **The model failed without looking different.** At step 43 it caught 0 of 24
  illicit transactions (seed 0), while all three label-free signals stayed
  inside their usual range.
- **Input shift is not evidence of detection.** It fired once in 8 steps before
  the shutdown and once in 7 after, for a single step each time.
- **The label-based alarm is only as fast as the labels.** It fires at step 43
  if labels for step 43 are available at once. If they arrive N steps late, so
  does the alarm. A step is about two weeks.

## Limitations

- This is one real event. It cannot show how the alarm would do on others.
- The false-alarm check covers only 8 steps. By design, a signal that behaves as
  before has about a 1 in 21 chance of a false alarm at each step.
- The limit for missed illicit transactions is high (0.77 for seed 0) because the
  rehearsal model also failed at step 24, catching 31 of 137. A smaller failure
  would go unnoticed.
- Only simple label-free signals were tried. Others might detect the change, but
  choosing one after seeing these results would need a new test period.
- XGBoost's settings were chosen on steps 30-34, which are part of the rehearsal.
