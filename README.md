# Predicting Under-5 Mortality in ASEAN with Random Forest

Predicting the under-5 mortality rate (U5MR, deaths per 1,000 live births) for 10 ASEAN countries from health, economic, and social indicators, and checking which factors the model actually relies on.

> Tools: Python, pandas, scikit-learn, Random Forest

![Feature importance](images/feature_importance.png)

## Context

Under-5 mortality is a core indicator of child health, and its drivers differ across countries and over time. This project asks two questions:

1. Can a Random Forest predict U5MR for future years, using indicators from earlier years?
2. Which indicators does the model rely on most, and how far can that ranking be trusted?

**Data:** ASEAN panel data, 10 countries x 2000-2022 (230 rows, 15 features), covering health spending, water and sanitation access, skilled birth attendance, GDP per capita, urbanization, gender inequality, air pollution, and school enrollment.
**Sources:**

- [World Bank Open Data](https://data.worldbank.org/) (World Development Indicators): under-5 mortality rate, GDP per capita, health expenditure per capita, unemployment, immunization (DPT, measles), births attended by skilled health staff, primary school enrollment, basic drinking water and sanitation access, PM2.5 air pollution, fertility rate, adolescent fertility rate, urban population.
- [UNDP Human Development Reports](https://hdr.undp.org/data-center/thematic-composite-indices/gender-inequality-index): Gender Inequality Index.
- [Our World in Data](https://ourworldindata.org/grapher/average-years-of-schooling) (UNDP series): average years of schooling.

Data was collected in 2025-2026 and compiled into a single file by the project team. See each provider's terms for reuse.

## Action

- **Data preparation:** integrated indicators from several domains into one panel, dropped four columns with too many gaps, and imputed missing values per country.
- **Leakage-safe imputation:** missing values are interpolated using **training years only** (before 2020). Later years are only forward-filled, so no information from the test period leaks backward.
- **Time-based split:** trained on 2000-2019 (200 rows) and tested on 2020-2022 (30 rows), instead of a random split, to mimic real forecasting.
- **Model:** `RandomForestRegressor` (100 trees for the baseline run, 300 trees for the 10-seed importance runs).
- **Checking the importance ranking** rather than trusting a single run:
  - impurity importance averaged over 10 random seeds
  - permutation importance on the test set
  - ablation (retraining without the top features)
  - leave-one-country-out (LOCO) validation to test generalization to unseen countries

## Result

**Prediction quality (test years 2020-2022):**

| Metric        | Value                 |
| ------------- | --------------------- |
| R2 (seed 42)  | 0.9523                |
| R2 (10 seeds) | 0.9520 +/- 0.0031     |
| RMSE          | 2.84 deaths per 1,000 |
| MAE           | 2.11 deaths per 1,000 |
| MAPE          | 11.50%                |

**Main predictors:** basic drinking water access and skilled birth attendance.

| Feature                       | Impurity importance (10 seeds) | Permutation importance (test) |
| ----------------------------- | ------------------------------ | ----------------------------- |
| Drinking water access         | 0.556 +/- 0.025                | 0.388                         |
| Skilled birth attendance      | 0.279 +/- 0.018                | 0.334                         |
| Gender inequality             | 0.069 +/- 0.010                | 0.020                         |
| GDP per capita                | 0.033                          | n/a                           |
| Health expenditure per capita | 0.018                          | n/a                           |

- Removing skilled birth attendance drops R2 from 0.9506 to 0.8649, so the model clearly depends on it. Removing gender inequality does not hurt (0.9553), so it is a weaker supporting factor.
- Correlated features share importance, so exact rankings should be read with care.

**Limitations (important):**

- **Association, not causation.** The model shows which indicators track U5MR, not what would reduce it.
- **Small test set:** only 30 rows.
- **Imputation:** about 49% of `skilled_birth_rate` values are imputed (only 6 of 30 test rows are observed values), plus 13.5% of gender inequality, 10.0% of school enrollment, and 8.7% of air pollution.
- **Unseen countries:** under leave-one-country-out validation, R2 falls to 0.62, so the model forecasts known countries much better than new ones.

## Repository structure

```
.
├── README.md
├── under5_mortality_asean.ipynb   # full analysis
├── data/
│   └── dataset_prediksi_u5mr.csv
├── images/                        # screenshots used in this README
└── requirements.txt
```

## How to run

**Option 1: Google Colab (no installation)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/syakiranada/asean-under5-mortality-analysis/blob/main/under5_mortality_asean.ipynb)

Click the badge, then choose _Runtime > Run all_. The notebook loads the dataset directly from this repository.

**Option 2: locally**

```bash
git clone https://github.com/syakiranada/asean-under5-mortality-analysis.git
cd asean-under5-mortality-analysis
pip install -r requirements.txt
jupyter notebook under5_mortality_asean.ipynb
```

The notebook's comments and explanations are written in Indonesian.

## Credits and revision notes

This project started as a group assignment for a Data Science course, done by a team of five students. The original group work covered data collection, exploratory analysis, and the baseline Random Forest model.

This repository contains a revised version by Syakira Nada Nirwana, which:

- fixes data leakage in the imputation step,
- replaces single-run feature importance with 10-seed impurity and permutation importance,
- adds ablation and leave-one-country-out validation,
- updates the conclusions accordingly.

The original version reported R2 0.9538 with a different feature ranking. The numbers above come from the revised notebook.

## Usage

This repository is shared for portfolio and learning purposes. The underlying data belongs to the sources listed above and is subject to their terms.
