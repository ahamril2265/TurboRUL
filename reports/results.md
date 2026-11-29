# Results

Val = 20 held-out training engines, all cycles, vs RUL capped at 125. Test = official FD001 test set, last cycle of each of 100 engines, vs raw true RUL (NASA score = sum over engines; lower is better for every column).

| Model | Val RMSE | Val MAE | Val NASA (mean/row) | Test RMSE | Test MAE | Test NASA (sum) | Test RMSE (capped y) |
|---|---|---|---|---|---|---|---|
| baseline_mean | 41.72 | 36.93 | 315.94 | 43.10 | 35.90 | 34053.00 | 41.98 |
| baseline_linear | 20.23 | 16.21 | 7.01 | 21.86 | 17.59 | 1299.10 | 20.78 |
| baseline_rf | 17.01 | 12.32 | 7.72 | 17.86 | 12.79 | 901.11 | 16.84 |
| xgb_default | 13.01 | 8.91 | 2.99 | 15.32 | 11.16 | 394.35 | 14.08 |
| xgb_tuned | 12.85 | 9.00 | 2.78 | 15.94 | 11.67 | 417.56 | 14.64 |
| lstm | 11.52 | 7.91 | 2.15 | 15.07 | 11.10 | 421.14 | 13.94 |
| lstm_mean_3_seeds | 11.48 | 8.01 | 2.11 | 14.75 | 10.94 | 376.08 | 13.55 |
