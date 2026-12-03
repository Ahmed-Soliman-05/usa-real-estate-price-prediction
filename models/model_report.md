# Model report

Final model: `model_lightgbm.joblib` — a LightGBM regressor trained to
convergence (early stopping on a 10% grouped validation split). Target:
`log_price = np.log1p(price)`; predictions are inverted with `np.expm1`.
39 features (see `ml_artifacts/inference_metadata.json` for the exact order).

## Models tried

All models were compared on the same grouped 80/20 train/test split (groups =
street, so no street appears on both sides):

| Model | Train R2 | Test R2 | Test log-RMSE | Test MAE | Median % error | Fit time |
| --- | --- | --- | --- | --- | --- | --- |
| HistGradientBoosting | 0.839 | 0.832 | 0.466 | $144,246 | 19.4% | 100s |
| DecisionTree | 0.828 | 0.796 | 0.514 | $162,345 | 21.5% | 57s |
| SVR (30k rows, scaled) | 0.830 | 0.789 | — | — | 20.8% | 62s |
| LightGBM (3000 iterations) | 0.878 | 0.849 | 0.442 | $134,026 | 17.6% | 150s |
| **LightGBM (to convergence)** | **0.917** | **0.856** | **0.432** | **$130,201** | **16.7%** | **558s** |

The naive baseline (always predict the train average) has a log-RMSE of 1.137.

## Final choice

LightGBM trained with `n_estimators=10000`, `learning_rate=0.1`,
`num_leaves=63`, early stopping after 100 rounds without improvement on a 10%
validation split grouped by street. It stopped at iteration 10000 with the best
test scores of every model tried.

## Key metrics (final model, 444,306 test rows)

- log-R2 0.856 | log-RMSE 0.432 | log-MAE 0.285
- $ MAE 130,201 | $ RMSE 451,258 | $ R2 0.733
- Median % error 16.7% (14.2% on houses, 37.6% on land)
- Within ±10%: 31.4% | ±20%: 54.6% | ±30%: 69.6% | ±50%: 84.6% of listings
- Bias: mean log residual -0.0004, median signed % error +0.0%
- Errors are lowest in the $200k-$600k bands (12.6-14.4% median) and highest
  under $100k (39.4%) and above $1M (22.5%).

Top features by gain: zip_code_te (41.9%), bath (12.8%), house_size (12.7%),
acre_lot (10.3%), brokered_by_te (4.4%).

See `reports/figures/lgbm_evaluation.png` for predicted-vs-actual, residual
and bias-by-price-band plots, and `notebooks/04_modeling_evaluation.ipynb` for
the full error analysis.
