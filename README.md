# Loan default analysis

Exploratory analysis and cleaning of 20,000 loan applications, to find what is associated with payment difficulties. This is the groundwork for a default model; no model has been trained yet.

## What the data shows

- **Imbalanced target:** 7.7% of clients (1,549) had payment difficulties.
- **External credit scores matter most:** `ext_source_3` and `ext_source_2` have the strongest correlations with default, about -0.16 each. Higher scores go with fewer defaults. Every other numeric correlation is below 0.06.
- **Job type separates risk:** default rates range from 1.6% to 12.7% across organization types and from 4.5% to 14.8% across occupations.
- **Missing data:** 16 of 68 columns have gaps, led by `occupation_type` (31%) and `ext_source_3` (20%).
- **A hidden code:** 3,599 rows store 365243 in `days_employed`, which the cleaning treats as "not employed" instead of a real duration.
- **Redundant features:** seven pairs correlate above 0.8, such as credit amount and goods price (0.99).

These are associations, not causes.

## Contents

| File | Purpose |
|---|---|
| `part-1-eda.ipynb` | Data quality, cleaning, imputation, outlier capping, rare-category binning |
| `part-2-visualization.ipynb` | Charts by variable and by default status |
| `tests/` | 29 checks on the cleaned data |
| `work-flow.md` | Plan, including the parts not yet built |
| `case_data.csv` | Source data |

## Run it

Python 3.12. The versions matter: Part 1 failed with the newer pyjanitor/pandas combination tried.

```bash
pip install pandas==2.2.3 pyjanitor==0.31.0 scikit-learn==1.7.2 \
  numpy plotnine matplotlib seaborn jinja2 pytest notebook
jupyter notebook part-1-eda.ipynb   # run all cells; writes processed_data/
python run_tests.py
```

## Status

- [x] Part 1: data quality and cleaning
- [ ] Part 2: visualization (needs a fix: it expects the original uppercase column names)
- [ ] Part 3: encoding and temporal features
- [ ] Part 4: feature engineering and modelling

**Known issues:** 24 of 29 tests pass. Three fail because `employment_years` keeps 3,599 missing values, one because the saved feature list omits the new year columns, and one because capping outliers left `amt_req_credit_bureau_hour` with a single value. The imputation summary table in Part 1 also pairs variables with the wrong medians (display only).
