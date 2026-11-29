# Learning Notes

Plain-English notes on the concepts used in each phase.

## Phase 0 — Project Setup

- **Virtual environment:** an isolated Python install for this project, so package versions
  here never clash with other projects.
- **Pinned dependencies:** `requirements.txt` lists exact versions so the project gives the same
  results on another machine or in CI (reproducibility).
- **Config file + pydantic:** all tunable numbers (RUL cap, window size, seed, validation share)
  live in `configs/config.yaml`, not scattered through code. pydantic validates them on load, so a
  bad value fails immediately.
- **Random seed:** ML training uses randomness (weight init, shuffling). Fixing the seed makes a
  run repeatable.
- **`src/` layout + editable install:** `pip install -e .` makes `import turborul` work from
  anywhere, and tests import the package the same way users will.

## Phase 1 — Data Ingestion & EDA

- **Time series:** a sequence of measurements ordered in time. Here each engine has one row per
  *cycle* (one flight) with 3 operating settings and 21 sensor readings.
- **Run-to-failure:** in the training set every engine is observed from healthy until it fails, so
  the last cycle *is* the failure point and RUL at any earlier cycle = last cycle − current cycle.
  The test set is cut off before failure; `RUL_FD001.txt` gives the true remaining life at the cut.
- **What the sensors are (high level):** temperatures, pressures, fan/core speeds, fuel-flow ratios
  and bleed enthalpy measured at stations along the engine (fan, compressor, combustor, turbine).
  As the high-pressure compressor degrades, several of these drift in a consistent direction.
- **Constant features carry no information:** a column with the same value in every row cannot
  help distinguish healthy from worn engines. It only adds noise/dimensions, and can break scalers
  (division by zero std). Drop it.
- **Beware relative spread:** s2, s8, s13 vary by a tiny fraction of their mean but still follow a
  clear degradation curve. "Small number" does not mean "no signal"; judge by distinct values and
  by the relationship to time-to-failure.
- **Leakage note (for later):** time-to-failure was used here only for *looking* at the data. Never
  use it (or test data) to choose scalers/features that are then fit on the wrong split.
- **Rows are not independent:** consecutive cycles of one engine are strongly correlated, so later
  splits must be by engine ID, not by random row.

## Phase 2 — Labeling & Preprocessing

- **RUL label:** for a training engine, RUL at a cycle = (engine's last cycle) − (this cycle). The
  last row is 0. Test engines stop early; their true RUL at the cut-off comes from `RUL_FD001.txt`.
- **Piecewise-linear cap (125):** an engine that is still healthy shows almost no sensor change, so
  "300 cycles left" and "250 left" look identical to the model. Clipping the target at 125 means we
  only ask for precision where the sensors carry information. The label then looks like a flat line
  at 125 that turns into a straight ramp down to 0.
- **Scaling (Min-Max):** sensors have very different units (e.g. ~1400 vs ~47). Rescaling each to
  0–1 helps neural networks train; tree models don't need it but are unaffected.
- **Leakage — scaler:** min/max must come from training engines only. Using validation/test rows
  would let unseen data influence preprocessing. Unseen values outside 0–1 are normal.
- **Leakage — split:** consecutive cycles of one engine are almost identical. A random *row* split
  puts near-duplicates in train and validation, so the validation score is falsely optimistic.
  `GroupShuffleSplit` on `unit_id` holds out whole engines (20 of 100).
- **Test cut-off rows:** the model is scored on one row per test engine (its last cycle). The full
  test trajectories are saved too, because the LSTM (Phase 5) needs the preceding window.

## Phase 3 — Metrics, Baselines & Experiment Tracking

- **Why baselines matter:** a number like "RMSE 18" means nothing alone. Baselines give the
  reference points: the mean predictor is the floor ("know nothing"), linear regression shows how
  much a simple model gets, and a random forest shows what a generic non-linear model gets. Every
  later model (XGBoost, LSTM) must beat these to justify its complexity.
- **RMSE vs MAE:** both are in cycles. MAE is the average miss. RMSE squares errors first, so a few
  big misses raise it a lot. If RMSE is much larger than MAE, errors are uneven (some engines are
  badly wrong). Here RF has RMSE 17.9 vs MAE 12.8, so a few engines drive the error.
- **NASA score (asymmetric):** d = predicted − true. Late predictions (d > 0) use exp(d/10) and early
  ones exp(−d/13), so being 10 cycles late costs more than 10 early. A late call can mean an engine
  fails before maintenance; an early call only wastes remaining life. The total is a *sum* over
  engines, so it is dominated by a few large late errors and grows with the number of engines.
- **Two evaluation sets:** validation (20 held-out training engines, every cycle, capped RUL) is for
  model selection. The official test set (last cycle of 100 engines) is for the final headline
  number. We must not tune on the test set.
- **MLflow:** records the parameters, metrics and files of each run so experiments stay comparable
  and reproducible instead of living in notebook memory.

## Phase 4 — Feature Engineering + XGBoost

- **Gradient boosting (intuition):** build many small decision trees one after another. Each new
  tree is trained to fix the mistakes (residuals) the trees so far still make, and its output is
  added with a small weight (the learning rate). Many weak trees together form a strong model.
- **Rolling features:** one sensor reading is noisy and says little about *where on the degradation
  curve* the engine is. Over the last 5/10/20 cycles we compute the mean (denoised level), std
  (instability), min/max (extremes) and slope (is it drifting up/down, how fast). The slope is the
  least-squares trend inside the window. `cycle` (engine age) is added too.
- **No look-ahead:** the feature at cycle k may only use cycles <= k. Otherwise the model sees the
  future at training time but not in deployment. A unit test changes future rows and checks that
  past features do not change. Windows also never cross engines.
- **Overfitting and early stopping:** more trees always lower the training error, but at some point
  the error on unseen engines stops improving and then rises (the model memorises noise). Early
  stopping watches the held-out engines and stops when there has been no improvement for N trees.
  Caveat: since validation chooses the stopping point, validation scores are slightly optimistic;
  the untouched test set is the honest number.
- **Cross-validation with groups:** Optuna scores each hyper-parameter set with 5-fold
  `GroupKFold` where every fold holds out *whole engines* (same leakage reason as Phase 2). The
  average held-out RMSE is the objective; averaging over 5 splits is less noisy than one split.
  Hyper-parameters are tuned on training engines only; the validation engines are not used for
  tuning and the test set is never used.
- **Reading SHAP:** SHAP assigns each feature a contribution to one prediction (positive pushes the
  predicted RUL up, negative pushes it down) so contributions add up to prediction − baseline.
  Bar plot = average |contribution| (global importance). Beeswarm = each dot is one row; colour is
  the feature value (red = high), position is its push on the prediction. Waterfall = the
  breakdown for a single engine.

## Phase 5 — Deep Learning: LSTM

- **Neural network:** layers of simple units. Each unit takes a weighted sum of its inputs and
  applies a non-linear function. Training adjusts the weights by gradient descent to shrink the
  loss (here MSE) on the training data.
- **Why windows:** an LSTM expects a *sequence*. One row cannot show a trend, so each sample is the
  last 30 cycles of one engine (a 30 x 14 table) with the RUL at the final cycle as label. Stride 1
  means every cycle ends a window. The network learns its own temporal features, so the hand-made
  rolling statistics of Phase 4 are not needed.
- **What an LSTM remembers:** it processes the window one cycle at a time and keeps a memory (cell
  state). Learned gates decide what to write, keep or forget at each step, so it can hold on to a
  slow drift over many cycles while ignoring one-cycle noise. The final hidden state summarises the
  window and a dense layer turns it into one number.
- **Epochs and batches:** an epoch is one pass over all training windows. Inside an epoch the data
  is shuffled and fed in batches (256); weights are updated after every batch. Adam is the
  optimiser; the learning-rate scheduler halves the rate when validation stops improving.
- **Reading training curves:** both curves falling = learning. Training keeps falling while
  validation flattens or rises = overfitting (stop, add dropout/less capacity/more data). Both high
  and flat = underfitting. Early stopping keeps the weights from the best validation epoch.
- **Target scaling:** targets are divided by the RUL cap (125) so the network outputs numbers near
  0-1; predictions are multiplied back to cycles before any metric is computed.
- **Variance across seeds:** weight initialisation and batch order are random, so one run can be
  lucky. We train 3 seeds and report mean and spread. Seeds fix a run's randomness; they do not
  make a single run representative.

## Phase 6 — Evaluation & Error Analysis

- **One evaluation path:** training scripts and `evaluate.py` call the same scoring function, and
  `evaluate.py` re-loads every saved model from disk. It prints the difference to the numbers logged
  during training (0.000 for all six models), which proves the saved artefacts really are the models
  that were measured, and that reloading works - a prerequisite for serving them in an API.
- **Aggregate numbers hide structure:** one RMSE per model says nothing about *where* it fails.
  Slicing the error by true RUL, by early/late direction and by engine shows what to fix.
- **Early vs late:** `d = predicted - true`. Early (d < 0) is conservative; late (d > 0) is the
  dangerous side and is penalised more by the NASA score. A model can have a good RMSE yet a worse
  NASA score if its errors lean late.
- **Why error is largest for long remaining life:** early in life sensors barely move, so engines
  with 90+ cycles left look alike. The RUL cap also makes it impossible to predict above 125, so an
  engine with a true RUL of 145 carries an error of at least 20 cycles by construction.
- **Trajectory plots:** predicting at every cycle shows how a prediction evolves. Good behaviour is
  a flat line at the cap early on, then a steady decline that merges with the true line.
- **Correlated errors:** if two different models make the same mistakes (here error correlation
  0.85), the cause is mostly in the data (engines whose sensors look healthier or worse than their
  real remaining life), not in the choice of model. That limits what another model type can gain.
- **Model selection discipline:** the final model is chosen with reasons that do not rely on
  squeezing the last bit of test RMSE. With 100 test engines a single RMSE is uncertain by about
  +-2.7 cycles; a paired bootstrap (resample engines, compare the models on the same resample)
  shows whether a difference between two models is real or could be luck.

## Phase 7 — Inference API (FastAPI)

- **Training vs serving:** a model in a notebook is not a product. Serving means a long-running
  process that loads the model once and answers requests quickly with the *same* preprocessing as
  training. The biggest serving bug in ML is training/serving skew: slightly different scaling or
  features at prediction time. Here a test sends raw sensors from real test engines through the API
  and checks that the result equals the offline pipeline's prediction.
- **What the API must reproduce:** raw sensors -> the training scaler (loaded from disk, never
  re-fit) -> rolling features (mean/std/min/max/slope over 5/10/20 cycles) -> XGBoost -> clip to
  [0, 125]. Only the last 20 cycles can affect the features of the last cycle, so older rows are
  dropped without changing the answer (tested).
- **Input validation with pydantic:** bad input is rejected before the model sees it, with an
  error that says where the problem is (e.g. the missing `s7` in reading 3). We require all 14
  sensors, at least 20 *consecutive* cycles (the features assume consecutive cycles), finite
  numbers, and unique ids in a batch. HTTP 422 = "your request is well-formed JSON but invalid".
- **Load once, at startup:** FastAPI's lifespan hook loads the model a single time; each request
  only does the cheap computation. If the files are missing the app refuses to start with a message
  that tells you which command creates them.
- **Health status:** RUL > 80 healthy, 30-80 warning, < 30 critical (thresholds live in
  `config.yaml`, validated so critical < healthy). The edges belong to "warning".
- **Dependency footprint:** the API imports XGBoost, pandas and scikit-learn only. A test asserts
  PyTorch, SHAP and Optuna are not imported, which is what keeps the Docker image small (Phase 9).
- **Auto-docs:** FastAPI generates an OpenAPI spec and an interactive page at `/docs` from the
  pydantic schemas, so the documentation cannot drift from the code.

## Phase 8 — Fleet Health Dashboard (Streamlit)

- **Why the dashboard calls the API:** the dashboard and the model are separate programs. If the
  dashboard loaded the model itself, any other client (a script, another system) would have to
  copy that logic and could drift from it. Going through the API means one place that applies the
  scaler and the features, and the dashboard is just a client like any other.
- **Streamlit's execution model:** the script re-runs top to bottom on every click. Cheap steps
  just re-run; expensive ones (reading data, 100 API predictions) are wrapped in `st.cache_data`
  so they run once per distinct input. Cache keys include the model version, so a new model never
  shows stale predictions.
- **Keeping logic out of the UI file:** everything that is not drawing (the HTTP client, the fleet
  table, the per-cycle trajectory, CSV parsing and its error messages) lives in `helpers.py` with
  no Streamlit import, so it is unit-tested against the real API app without a browser.
- **The trajectory view:** to draw "predicted RUL over time" the dashboard asks the API for the RUL
  as it would have been at each past cycle, using only data up to that cycle. This is how a
  monitoring system would have behaved in real time, and it shows how early the model notices
  degradation. A prediction is possible only from cycle 20 on (the longest window).
- **Latency matters once something calls the API many times:** the first version took ~87 ms per
  prediction (pandas group-by rolling), so one trajectory (~200 predictions) took ~20 s. A direct
  NumPy computation of only the last row's features is ~40x faster (~2 ms). A test proves it gives
  the same numbers as the training-time feature code, which stays the reference implementation.
- **Honest labelling:** the table's `true_rul (reference)` column comes from the NASA answer file
  and is marked as reference only; the SHAP figure was computed on the tuned model, and the page
  says so.

## Phase 9 — Packaging, CI & Documentation

- **Docker image vs container:** an image is a frozen filesystem (Python, libraries, our code and
  the model); a container is a running process started from it. The same image runs identically on
  any machine, which removes "works on my laptop".
- **Layer caching:** each Dockerfile step is a cached layer. We copy `requirements-serve.txt` and
  install dependencies *before* copying the source, so editing code does not reinstall libraries.
- **Small serving image:** the API and dashboard need XGBoost, pandas, scikit-learn, FastAPI and
  Streamlit, not PyTorch/SHAP/Optuna/MLflow (those are for training). That is why there are two
  pinned requirement sets: `requirements.txt` (everything) and `requirements-serve.txt` (image).
  PyTorch alone would add several hundred MB.
- **Compose:** declares several containers and how they connect. Services reach each other by
  name (`http://api:8000`), `depends_on` + a healthcheck makes the dashboard wait until the API
  answers `/health`, and bind mounts (`./data`, `./mlflow`) inject files that are too big or too
  changeable to bake into the image.
- **Training is not a service:** training is a batch job on a developer machine; only the small
  result (`models/final`) is deployed. Mixing the two makes images large and deployments slow.
- **Run as non-root:** the container user is unprivileged so a bug in the app cannot modify the
  system inside the container.
- **Continuous integration:** on every push GitHub Actions starts a clean machine, installs the
  pinned dependencies, and runs lint (ruff), format check (black) and the tests. Because the
  machine is clean, it catches "works only because of a file on my disk". Tests that need data
  files skip themselves when the files are absent, instead of failing.
- **MLflow in a container:** the UI reads the SQLite database and artefact folder created by local
  training. Runs, parameters, metrics and curves are visible; artefact *files* are stored with the
  host's absolute paths and open only from the host.
- **Check the size of what you built:** the first image was 2.36 GB. Looking at `docker history`
  (size per layer) and `du` inside the image showed that on Linux the default XGBoost package
  pulls in ~400 MB of NVIDIA GPU libraries. Using the CPU-only build (`xgboost-cpu`) cut the image
  to 1.24 GB. "Slim base image" does not make an image small if the dependencies are not.
- **Environment markers:** a line like `xgboost-cpu==3.2.0; sys_platform == "linux"` lets one
  requirements file install different (equivalent) packages per operating system.
