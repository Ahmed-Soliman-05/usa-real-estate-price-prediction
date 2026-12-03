# USA Real Estate Price Prediction

Predicting USA residential property prices with LightGBM. The model uses 39
features and predicts `log_price = np.log1p(price)`; predictions are converted
back to dollars with `np.expm1`. The project covers the full pipeline:
exploratory data analysis, cleaning, feature engineering, preprocessing, model
comparison and evaluation, plus a Streamlit web app for interactive valuations.

Final model (LightGBM, 444,306 held-out test rows):

| Metric | Value |
| --- | --- |
| log-R2 | 0.856 |
| log-RMSE | 0.432 |
| MAE | $130,201 |
| Median % error | 16.7% (14.2% houses, 37.6% land) |
| Within ±20% of the actual price | ~55% of listings |

## Dataset

The dataset is `realtor-data.csv` from the Kaggle
[USA Real Estate Dataset](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset)
(~2.2M listings: status, price, bed, bath, acre_lot, city, state, zip_code,
house_size, prev_sold_date, brokered_by, street).

The data is **not committed** to this repository (`.gitignore` excludes `*.csv`
and `*.parquet`). To reproduce the pipeline, download `realtor-data.csv` from
Kaggle and place it in `data/raw/`.

## Repository structure

```
usa-real-estate-price-prediction/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── data/                          # not committed; .gitkeep placeholders only
│   ├── raw/                       # put realtor-data.csv here
│   ├── interim/                   # realtor_clean.csv / .parquet
│   └── processed/                 # features + model-ready train/test tables
├── notebooks/                     # run in order
│   ├── 01_eda.ipynb
│   ├── 02_cleaning_feature_engineering.ipynb
│   ├── 03_preprocessing.ipynb
│   └── 04_modeling_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py                  # paths, constants, target name, random seed
│   ├── data.py                    # load raw data, clean it, train/test split
│   ├── features.py                # feature engineering + preprocessing
│   ├── models.py                  # training and prediction
│   ├── evaluation.py              # metrics and plots
│   └── predictor.py               # inference engine used by the app
├── models/
│   ├── model_lightgbm.joblib      # final trained model (57 MB)
│   └── model_report.md            # models tried, final choice, key metrics
├── ml_artifacts/                  # preprocessing artifacts for inference
│   ├── inference_artifacts.joblib
│   └── inference_metadata.json
├── reports/
│   └── figures/
│       └── lgbm_evaluation.png
├── app/
│   ├── app.py                     # Streamlit app
│   └── assets/hero_residence.jpg
└── tests/
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the notebooks

Run them in order from the repo root. They are self-contained (no imports from
`src/`) and expect `realtor-data.csv` in the working directory:

1. `notebooks/01_eda.ipynb` — first look at the data: types, missing values,
   duplicates, suspicious dates and values.
2. `notebooks/02_cleaning_feature_engineering.ipynb` — type fixes, invalid
   values to missing, hierarchical median imputation, outlier caps, log/ratio
   features, date features, location and area-price features.
3. `notebooks/03_preprocessing.ipynb` — grouped 80/20 train/test split by
   street, median fills, target encoding (out-of-fold on train), one-hot
   encoding, scaling.
4. `notebooks/04_modeling_evaluation.ipynb` — trains HistGradientBoosting,
   DecisionTree, LightGBM and SVR, compares them, evaluates the final LightGBM
   and saves `model_lightgbm.joblib`.

The same pipeline is also available as scripts:

```bash
python -m src.data         # raw -> data/interim/realtor_clean.*
python -m src.features     # clean -> data/processed/realtor_features.*
python -m src.models       # split, preprocess, train, save models/model_lightgbm.joblib
python -m src.evaluation   # metrics + reports/figures/lgbm_evaluation.png
```

## Running the app

From the repo root:

```bash
streamlit run app/app.py
```

The app loads `models/model_lightgbm.joblib` and the inference artifacts in
`ml_artifacts/` through `src/predictor.py` (39 features, target `log_price`,
predictions inverted with `np.expm1`).

## A note on the model file and GitHub

`models/model_lightgbm.joblib` is about 57 MB. GitHub's web upload UI caps
files at 25 MB, so push this repository with git from the command line (which
allows files up to 100 MB) instead of dragging files into the browser.

## License

MIT — see [LICENSE](LICENSE).
