# Operational clinical data: eICU-CRD

Code for the eICU-CRD results: the Stage 1 audit, the Stage 2 origin analysis (O3 to O5) and the
Stage 3 mortality-prediction experiments.

## Data

The data are not redistributed. eICU Collaborative Research Database v2.0 is available to
credentialed users from PhysioNet (<https://physionet.org/content/eicu-crd/2.0/>). Place the CSV
files (`patient.csv.gz`, `lab.csv.gz`, ...) in one directory. On first use the tables are imported
into a DuckDB file in that directory (`--db-path` to put it elsewhere).

## Analyses

```
python eicu_stage1_audit.py     --data-dir data/eicu    # reports/eicu_stage1_audit.md
python eicu_stage2_origins.py   --data-dir data/eicu    # reports/eicu_stage2_origins.md
python eicu_stage3_mortality.py --data-dir data/eicu    # reports/eicu_stage3_mortality.md
```

| Script | Content |
|---|---|
| `eicu_stage1_audit.py` | APACHE entries coded -1, missing values, table coverage, hospital medians of laboratory tests, repeated vital-sign values, standardised mortality ratio, duplicates, record timing, hospital and demographic composition, note table |
| `eicu_stage2_origins.py` | O3 table availability by hospital; O4 APACHE availability and early death; O5 mortality by arterial blood gas recording and by number of laboratory tests |
| `eicu_stage3_mortality.py` | XGBoost models of hospital mortality from measured values, from APACHE, and from measurement patterns only; performance in stays with low-variability vital signs and by ethnicity |
| `eicu_common.py` | Table import, table and field lists, hospital coverage |

## Definitions and parameters

| Quantity | Value | Where |
|---|---|---|
| Death | `hospitaldischargestatus` is `Expired`; a missing status counts as survival | `eicu_common.py` |
| Clinical tables | lab, medication, diagnosis, vitalPeriodic, nurseCharting, treatment | `eicu_common.py` |
| APACHE not available | value -1 in the 20 fields of `apacheApsVar`, or predicted mortality -1 | `eicu_common.py` |
| Low table coverage | fewer than 5% of a hospital's stays have a row | `eicu_stage1_audit.py` |
| Hospital median of a laboratory test | positive results, hospitals with at least 30 results | `eicu_stage1_audit.py` |
| Long run of a repeated vital sign | more than 20 consecutive identical readings over more than 120 minutes | `eicu_stage1_audit.py` |
| Early death | death with a unit stay under 24 hours | `eicu_stage2_origins.py` |
| Cohort | first unit stay per patient (lowest `patientunitstayid`), unit stay of at least 4 hours (or 24 hours), any laboratory result, at least 12 `vitalPeriodic` rows | `eicu_stage3_mortality.py` |
| Features | first 24 hours, never after unit discharge; 12 laboratory tests; temperature within 25 to 45 °C; BMI clipped to 10 to 80; missing values set to zero with an indicator | `eicu_stage3_mortality.py` |
| APACHE features | score and predicted mortality of the first result row per stay | `eicu_stage3_mortality.py` |
| Measurement patterns | per laboratory test: ordered, number of results, time of first result; totals and hourly density of laboratory and vital-sign records (45 features); missing times set to the training-fold mean | `eicu_stage3_mortality.py` |
| Model | XGBoost, 200 trees, depth 5, learning rate 0.05, row and column subsampling 0.8, minimum child weight 10; stratified 5-fold cross-validation, seed 42 | `eicu_stage3_mortality.py` |
| Low-variability vital signs | more than 50% of at least 20 SpO2 readings equal 100, or at least 50 heart-rate readings with fewer than 5 distinct values, first 24 hours | `eicu_stage3_mortality.py` |
| Positive prediction | score at or above the quantile that makes the positive share equal to the mortality rate | `eicu_stage3_mortality.py` |
| Ethnic groups reported | at least 50 stays | `eicu_stage3_mortality.py` |
| Intervals | 95% percentile bootstrap over stays, 1,000 resamples (`--n-boot`), seed 42 | `eicu_stage3_mortality.py` |

Requirements: `pandas`, `numpy`, `duckdb`, `scikit-learn`, `xgboost`, `tabulate`.
