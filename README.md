# QRT Factor Attention

The challenge asks for next-day returns for 50 test stocks. For each stock, the model uses its previous 250 daily returns. A submission contains a loading matrix `A ∈ R^(250×10)` and a coefficient vector `β ∈ R^10`, with `AᵀA = I`. The score is the mean daily cross-sectional cosine over 504 dates.

The [V1 report](benchmark_report/qrt_1st_mini_project.pdf) and [Attention report](attention_report/main.pdf) include their LaTeX sources.

## Setup

Use Python 3.11 and the adjacent `data_preprocessor` checkout. Run the following commands from this repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install ../../data_preprocessor -r attention_version/requirements.txt
python -m unittest discover -s tests
```

Put the challenge files in `benchmark/data/`. `QRTCSVSource` checks their digests and stock and date order.

| File | SHA-256 |
| --- | --- |
| `X_train_YG7NZSq.csv` | `088fc3b86b4654bff071b6c17f40428b6242be753761e7d803e4570730019559` |
| `Y_train_wz11VM6.csv` | `b4e62b12014c9fc98ab7c998fcb2dcf6443274ab7647f37b4e7d806aaf4a1f72` |

## Run

```bash
python -m benchmark.benchmark
python -m benchmark.verify
python -m attention_version.refit_v1
python -m attention_version.cross_section_experiment
python -m attention_version.verify_report
```

V1 writes its submission to `benchmark/results/submission.csv`. Attention writes its submission to `attention_version/results/cross_section/submission.csv`. Git ignores source data, generated results, and local checks. The historical V1 parameters are in `benchmark/reference/submission.csv`.

## Scores

| Model | Local five-fold cosine | ENS public score |
| --- | ---: | ---: |
| V1 | 0.039683 | 0.0831 |
| Correlation and volatility attention | 0.059923 | 0.052 |
| Residual model with equal time weights | 0.065849 | — |
| Residual attention | 0.066243 | — |

The local score joins the five held-out groups into one 50-stock cross-section before calculating each daily cosine. Attention adds 0.000394 over its equal-weight control on these folds. Full-sample training scores are 0.133349652400 for V1 and 0.093198713 for residual attention.

## Code

- `benchmark/benchmark.py` defines `StiefelTrainer` and the Cayley retraction.
- `benchmark/model.py` defines the fixed model, cosine calculation, and CSV checks.
- `attention_version/cross_section_model.py` defines `ResidualAttentionTrainer`.
- `data_preprocessor` contains data checks, windows, folds, projections, and token builders.
- `attention_version/README.md` lists commands for the correlation and volatility experiment.
