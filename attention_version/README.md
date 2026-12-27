# Attention Experiments

The repository contains three experiments. The residual model is covered in the [Attention report](../attention_report/main.pdf) and uses the official per-date, 50-stock cosine for its local evaluation.

## Residual model

Install dependencies and place the two challenge CSV files as described in the [repository README](../README.md). Run from the repository root.

```bash
python -m benchmark.benchmark
python -m benchmark.verify
python -m attention_version.refit_v1
python -m attention_version.cross_section_experiment
python -m attention_version.verify_report
```

`refit_v1` fits the V1 model separately on each group of 40 training stocks and saves the five models under `results/V1/`. The experiment fits a residual direction and its equal-weight control for each group of 40 stocks. It then assembles predictions for the five sets of ten held-out stocks.

The residual tokens use standardized returns after removing four common components. The weekly state is the cosine between each five-day residual and the same dates' mean return for the other training stocks. The monthly state is the log mean squared residual for each 20-day block. For each state, the most recent block is the query and earlier blocks are the keys.

Weekly scores are positive multiples of squared state differences. This rule favors blocks with more different peer overlap. Monthly scores are negative multiples of squared state differences. This rule favors blocks with similar residual energy. Softmax weights are rescaled to have mean one. The two score strengths are 0.5. Setting both to zero gives the equal-weight control.

The weighted residual products form a 250-lag direction. The model combines it with directions from two common modes and four clipped common modes. A rank-two Cayley transform maps the V1 loading matrix toward the combined direction. Least squares sets the coefficient scale. The exported model has fixed `A` and `β`, and satisfies `AᵀA = I`.

| Model | Local pooled cosine |
| --- | ---: |
| V1 | 0.039683 |
| Equal-weight residual model | 0.065849 |
| Residual attention | 0.066243 |

The attention weights add 0.000394 over equal weights on these folds. The public ENS score for this candidate is unknown. The output CSV is `results/cross_section/submission.csv`. Run `verify_report` to reconstruct the daily 50-stock predictions and check the scores.

## Correlation and volatility

Run the earlier experiment and then check its submission.

```bash
python -m attention_version.experiment
python -m attention_version.verify_report --include-corr-vol
```

Each sample contains 50 five-day tokens and 12 twenty-day tokens. A token has two states. The first is Pearson correlation between the stock and the equal-weight return of the other training stocks. The second is the log sample standard deviation, centered within the time scale and clipped to [−2, 2].

The latest block supplies the query. Each scale uses four learned coefficients to score past blocks by their correlation and volatility states. The softmax operates over past blocks only. The two sets of block weights are expanded to daily lags and averaged. Training fits the time coefficients by maximizing mean cosine similarity with an L-BFGS objective and a small coefficient penalty.

| Model | Local pooled cosine | ENS public score |
| --- | ---: | ---: |
| V1 | 0.039683 | 0.0831 |
| Correlation and volatility attention | 0.059923 | 0.052 |
| Residual model with equal time weights | 0.065849 | — |
| Residual attention | 0.066243 | — |

`experiment` writes per-fold scores, daily scores, state summaries, and the full-training submission under `results/corr_vol/`. The 0.059923 score joins the five held-out groups before calculating each daily cosine.

## Sequence attention

The original three-feature sequence model is in `model.py`, `run.py`, and `verify.py`. It uses mean return, RMS return, and block age as token features. Run these commands from the repository root.

```bash
python -m attention_version.run
python -m attention_version.verify
python -m attention_version.validate_export
```

This experiment scores each held-out group separately, using a different calculation from the pooled 50-stock results. Its data, model choices, and results are recorded in `results/runs.csv`, `results/v1_runs.csv`, `results/daily.csv`, and `results/summary.csv`.
