# Interview prep: TurboRUL

Every answer below is based on what was actually built and measured in this repo. `D-n` points to
the entry in [decisions.md](decisions.md) with the evidence; read it before an interview so you can
go one level deeper than the answer. Wording is first-person on purpose: make it yours.

---

## 60-second pitch

> I built an end-to-end predictive-maintenance system on NASA's C-MAPSS turbofan data. Given an
> engine's sensor history, it predicts the **remaining useful life** in operating cycles, so
> maintenance can be scheduled before failure. I started with baselines, then built XGBoost on
> rolling-window features and an LSTM on 30-cycle windows, and compared everything under one
> evaluation protocol with engine-level splits so there's no leakage. XGBoost reaches a test RMSE
> of about 15.3 cycles against 17.9 for a random forest and 43 for predicting the mean, and the
> LSTM is statistically indistinguishable on 100 test engines (14.75 ± 0.29 over three seeds; a
> paired bootstrap interval for the difference includes zero), so I deployed XGBoost: it's
> explainable with SHAP and needs no PyTorch to serve. It runs behind a validated FastAPI service
> and a Streamlit fleet dashboard that calls the API, packaged with Docker Compose and tested
> (60 tests, including one that checks the API gives the same answer as the offline pipeline). The
> part I'm proudest of is that I measured where the models fail, not just their average error:
> they're accurate close to failure, which is what matters, and weak mid-life.

---

## Numbers to have in your head

| Fact | Value |
|---|---|
| Data | NASA C-MAPSS **FD001**: 100 train engines (run to failure), 100 test engines (cut off), 1 operating condition, 1 fault mode; train lifetimes 128-362 cycles (mean 206) |
| Inputs used | 14 of 21 sensors (8 columns dropped: `op_setting_3`, s1, s5, s6, s10, s16, s18, s19) |
| Label | RUL capped at **125** cycles |
| Split | 80 train / 20 validation **engines**, seed 42 |
| Mean predictor | test RMSE 43.10 |
| Linear regression | test RMSE 21.86 |
| Random forest | test RMSE 17.86, NASA 901 |
| **XGBoost (deployed)** | val 13.01, test RMSE **15.32**, MAE 11.16, NASA **394** (112 trees) |
| XGBoost, Optuna (30 trials) | val 12.85, test 15.94 (no gain; slightly worse, see D-24) |
| LSTM (3 seeds) | val 11.48, test **14.75 ± 0.29**, NASA 376 ± 37 |
| Error correlation XGB vs LSTM | 0.85 (19 of 100 engines off by > 15 cycles for both) |
| Test-set uncertainty (bootstrap, 100 engines) | each model's RMSE 95% interval about 12.6-18; XGB minus LSTM +0.26 [-1.6, +2.2]; default minus tuned -0.61 [-1.17, -0.02] |
| Error by remaining life (XGB test RMSE) | 7.5 (0-30 left), 10.2 (31-60), 22.2 (61-90), 13.9 (91-125), 24.2 (> 125) |
| Top SHAP feature | `cycle` (mean abs 8.4), then rolling means of s15, s4, s2 |
| API | `/health /model /predict /predict/batch`, 20 consecutive cycles required |
| Serving speed | 87 ms to 2.2 ms per prediction after the NumPy fast path |
| Docker image | 2.36 GB to 1.24 GB after switching to `xgboost-cpu` |
| Tests | 60 (59 + 1 data-dependent test that skips without data) |

---

## 20 likely questions

### The problem and the data

**1. What is RUL and why predict it?**
Remaining useful life is the number of operating cycles an engine has left before failure.
Replacing parts too early wastes money, too late risks a breakdown, so a good RUL estimate lets
maintenance be scheduled just in time. I treated it as regression from the sensor history so far.

**2. What data did you use, and how much should we trust results on it?**
NASA C-MAPSS FD001: a physics-based *simulation* of turbofan degradation, with 100 run-to-failure
training engines and 100 truncated test engines whose true RUL is given separately. It has one
operating condition and one fault mode (high-pressure compressor degradation), which makes it the
simplest subset. So the results show the method works on a clean benchmark; they don't prove it
would work on a real fleet with noisy sensors, many operating regimes and unlabeled failures.

**3. Why cap the RUL at 125? (D-5)**
Early in life an engine is healthy and its sensors barely move, so "300 cycles left" and "250 left"
look identical to the model; asking for that precision only adds noise. Capping the training label
at 125 focuses learning on the degradation phase. It is the standard value for this benchmark, and
the plots show sensors start bending in roughly the last 100-150 cycles. The cost is real: 11 of
the 100 test engines have a true RUL above 125, so the model has at least about 20 cycles of
unavoidable error on those (D-17). I'd tune the cap as a hyper-parameter if I had more time.

**4. How did you choose which sensors to drop? (D-4)**
From the data, not from memory: constant columns (std = 0) and columns with only two distinct
values, giving 8 dropped columns and 14 sensors kept. My first rule, relative spread, was wrong: it
wrongly flagged s2, s8, s13, which have a tiny scale but a clear degradation trend (|correlation|
about 0.56-0.61 with time-to-failure). The EDA notebook showed it, so I changed the rule to
"constant or at most 10 distinct values". It's a good example of checking a heuristic against a plot.

### Leakage and evaluation

**5. How did you avoid data leakage? (D-6, D-7)**
Three things, each with a test. (a) Validation holds out whole **engines** (`GroupShuffleSplit` on
`unit_id`), never random rows. (b) The Min-Max scaler is fitted on the training engines only.
(c) Rolling features use only the current and past cycles of one engine, and a test checks that
changing future rows doesn't change past features. The test set is never used to tune anything.

**6. Why split by engine and not by row?**
Consecutive cycles of one engine are almost identical. A random row split puts near-duplicates in
both train and validation, so the model effectively memorises each engine and the validation score
looks far better than it will on a new engine.

**7. Explain the NASA score. Why is it asymmetric? RMSE vs MAE?**
With `d = predicted - true`, the score per engine is `exp(-d/13) - 1` for early predictions and
`exp(d/10) - 1` for late ones, summed over engines (lower is better). Late is penalised harder
because predicting too much remaining life can mean the engine fails before maintenance, whereas
early only wastes some life. RMSE squares errors so a few big misses dominate it; MAE is the
typical miss. For the random forest RMSE 17.9 vs MAE 12.8 told me a few engines were badly wrong.
The NASA total grows with the number of engines, so I only compare it on the 100-engine test set.

### Models

**8. What features did XGBoost use, and why rolling windows? (D-11)**
For each sensor, over the last 5, 10 and 20 cycles: mean, standard deviation, min, max and the
least-squares slope, plus the raw sensors and the cycle number: 225 features. A single reading is
noisy and says little about where the engine is on its degradation curve; the recent trend and
level do. They are computed per engine from past data only.

**9. Explain gradient boosting and early stopping. How did you tune? (D-12)**
Gradient boosting builds small trees one after another, each fitted to the errors the previous
ones still make, and adds them with a small learning rate. Early stopping watches the held-out
engines and stops adding trees when they stop improving (the default model stopped at 112 trees).
Because validation picks the stopping point, validation scores are slightly optimistic. Tuning was
Optuna (30 trials) with 5-fold CV **grouped by engine** on training engines only. It improved
validation (12.85 vs 13.01) and CV but not test (15.94 vs 15.32; bootstrap difference -0.61 with
interval [-1.17, -0.02], i.e. if anything slightly worse), so I kept the simpler default.

**10. How does the LSTM work and what did you decide about windows? (D-13, D-14)**
Each sample is the last 30 cycles of one engine (30 x 14), labelled with the RUL at the last cycle.
A 2-layer LSTM (hidden 64, dropout 0.2) reads it cycle by cycle, keeping a memory of slow trends,
and a dense layer outputs the RUL. Training used MSE, Adam, a learning-rate scheduler and early
stopping on validation RMSE, and the target is divided by 125 so the output is near 0-1. Engines
with fewer than 30 cycles so far get their first row repeated, not zeros, because after scaling 0
is a real sensor value. I did not tune the LSTM, so its numbers are a first, untuned result.

**11. Why did you report three seeds? (D-15)**
Neural-net results depend on initialisation and batch order, and the test set has only 100
engines. Seeds 42/43/44 gave test RMSE 15.07 / 14.36 / 14.82, so I report 14.75 ± 0.29. Choosing
the best seed on the test set would be selecting on test data.

### Results and model choice

**12. Which model won, and why did you deploy XGBoost? (D-16)**
Honestly, neither clearly won. The LSTM is better on validation (11.5 vs 13.0) and about 0.6 RMSE
better on test on average, but I bootstrapped the 100 test engines: XGBoost minus LSTM is +0.26
RMSE with a 95% interval of [-1.6, +2.2], so the data can't tell them apart. NASA scores are also
a tie (394 vs 376 ± 37), and the LSTM's score comes more from late predictions. I chose XGBoost
because it's as accurate as the data can show, exactly explainable with SHAP, a 1.1 MB
file, and the API needs no PyTorch. I chose default over Optuna-tuned on a validation tie plus
simplicity, and I disclosed that the test numbers happen to agree.

**13. Where do the models fail? (D-17)**
Error is smallest near failure (XGBoost test RMSE 7.5 for 30 cycles or fewer left; LSTM 3.4) and
largest mid-life (22-26 for 61-90 left), and engines above the 125 cap carry a built-in error of
20+ cycles. That's good news for maintenance: the last 30 cycles are what trigger action. Both
models make the same mistakes (error correlation 0.85), so the problem is mostly in the data
(engines whose sensors look healthier or worse than their real life), not the model type.

**14. `cycle` is your top SHAP feature. Is that a problem?**
It's a fair concern. Cycle number is the engine's age, and engine lifetimes range from 128 to 362
cycles, so age alone is only a rough guide; the model combines it with the sensor trends. On this
benchmark every engine starts at cycle 1 and runs until failure, so age is informative. On real
equipment, with partial histories, rebuilt parts or different usage, age would be less reliable. I
would test removing it (ablation) and see how much error rises, which I have not done.

### Engineering

**15. How do you stop training/serving skew? What did you find while building the dashboard? (D-18, D-21)**
The scaler is loaded from disk, never re-fitted, and the API reuses the same feature definition. A
test sends raw sensors of four real test engines through the API and requires the same RUL as the
offline evaluation. While building the dashboard I found the API took 87 ms per prediction (pandas
group-by rolling) and one trajectory needs about 200 predictions, so the page took well over 15
seconds. I added a
NumPy computation of only the last row's features (2.2 ms), kept the pandas version as the
reference, and added a test that all 225 features match.

**16. How is the API designed? (D-18)**
`POST /predict` takes recent raw readings (cycle + 14 sensors), `/predict/batch` takes up to 100
engines, `/health` and `/model` give status and metadata. pydantic rejects missing sensors, NaN,
too few cycles (the model needs 20) and non-consecutive cycles, with an error that names the
field. The status rule is healthy above 80, critical below 30, otherwise warning, set in config.
The model is loaded once at startup, and a test checks that importing the API doesn't import
PyTorch, SHAP or Optuna.

**17. What did you verify about Docker and CI, and what didn't you? (D-22)**
I built and ran the compose stack and checked the API, the dashboard and MLflow, and ran the CI
commands in a clean Linux container. That check found a 2.36 GB image caused by GPU libraries
pulled in by the default XGBoost wheel; `xgboost-cpu` brought it to 1.24 GB. I did **not** run the
GitHub Actions workflow itself (nothing was pushed), so I wouldn't say "CI is green" until it runs.

### Beyond this project

**18. How would you deploy this on real factory sensors? (not built)**
First, an honest gap analysis: the model was trained on simulated data with one regime, so I'd need
real run-to-failure or maintenance-labelled data and a feature check against real sensor ranges.
Then: a data pipeline that delivers cycle-aligned sensor windows (the API already takes the last
20+ cycles), the model behind the same API on the plant's infrastructure, a shadow mode where
predictions are logged and compared with maintenance outcomes before anyone acts on them, then
alerts based on the status thresholds. I would also need prediction intervals, since a point
estimate alone isn't enough for a maintenance decision.

**19. How would you detect model drift? (not built)**
Two layers. Input drift: compare incoming sensor distributions per window with the training
distributions (population stability index or KS test per sensor, for example with Evidently), and
watch the share of engines whose features fall outside the training range. Performance drift: as
engines fail or are serviced, compare past predictions with the realised RUL and track RMSE and
the NASA score over time, with a retraining trigger. A caveat I'd raise: true RUL labels arrive late
(only at failure), so input drift is the early warning and performance drift the confirmation.

**20. What would you do next, and what are you least sure about?**
Least sure: whether the LSTM-vs-XGBoost gap is real. I'd run repeated engine-grouped
cross-validation over all 100 labelled training engines to get a much tighter comparison than 100
test engines allow. Next steps in order of value: prediction intervals (conformal prediction),
the `cycle` ablation from question 14, multi-condition data FD002/FD004 with per-condition scaling,
tuning the cap and the LSTM, and a streaming replay demo.

---

## Limitations and honest caveats

- **Simulated data**, single operating condition and fault mode (FD001). Not validated on real
  sensors or FD002-FD004. Don't present the numbers as expected real-world accuracy.
- **Small test set**: 100 engines. A paired bootstrap shows XGBoost vs LSTM cannot be separated
  (interval contains zero) and each model's own test RMSE is uncertain by roughly ±2.7. The LSTM
  comparison uses seed 42 (the only LSTM with saved predictions). Only the LSTM has a seed
  spread; XGBoost's numbers are single fits.
- **Validation is slightly optimistic** because early stopping uses the validation engines, and the
  chosen final model and the cap were not tuned jointly on a held-out set.
- **Validation protocol differs from test**: validation scores all cycles (many easy early-life
  rows) against the capped RUL, while the official test scores one cycle per engine. Total NASA
  score is only comparable on the test set.
- **RUL cap** (125) is a modelling choice with a real cost on long-life engines.
- **Point predictions only**: no confidence or prediction intervals.
- **The LSTM was not tuned** and the optional CNN comparison was skipped.
- **`cycle` as a feature** assumes cycles start at 1 and engines age like the training engines.
- **Requires 20 consecutive cycles**; gaps are rejected, not repaired.
- **Docker/CI**: the stack was run on one Windows machine; the GitHub Actions workflow has not run.
- **Comparison with published results**: I did not reproduce any paper. Reported FD001 LSTM
  results are often quoted in the low-to-mid teens of RMSE; mine are in that range, but I haven't
  checked whether those papers use the same protocol (for example capping or evaluation on the last
  cycle only).

## Phrases to avoid

- "State of the art" or "beats the literature": not shown.
- "The LSTM is better" or "XGBoost is better": say "statistically indistinguishable on 100 test
  engines", then give the reasons for the choice.
- "CI is green": not run on GitHub.
- "Tuning improved the model": it improved validation/CV, not test (if anything slightly worse).
