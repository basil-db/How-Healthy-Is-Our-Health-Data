# Pharmacovigilance: FAERS (openFDA)

Code for the pharmacovigilance results: the Stage 1 audit, the Stage 2 origin analysis and the
Stage 3 signal-detection experiments on the 2025 openFDA drug adverse event reports.

## Data

The data are not redistributed. Download the drug adverse event files from
<https://open.fda.gov/data/downloads/> and flatten them into three kinds of parquet tables,
one row per report, per drug record and per reaction record (`*_report.parquet`,
`*_drug.parquet`, `*_reaction.parquet`). Column names are the openFDA field names joined by
underscores, for example `patient_patientsex` or `drug_openfda_generic_name`; every drug and
reaction row carries its `safetyreportid`.

```
python prepare_data.py --data-dir <per-file parquet> --out-dir data
```

writes one table of each kind with the columns used here.

## Analyses

```
python stage1_audit.py   --data-dir data    # reports/stage1_audit.md
python stage2_origins.py --data-dir data    # reports/stage2_origins.md
python stage3_signals.py --data-dir data    # reports/stage3_signals.md
```

| Script | Content |
|---|---|
| `stage1_audit.py` | Conformance, completeness, plausibility, uniqueness, timeliness, representativeness and informativeness of the extract, and the 0-7 report quality score |
| `stage2_origins.py` | P1 geography, reporter type and seriousness; P2 reaction terms by reporter type; P3 concentration of reporting; P4 brand and generic names; P5 co-reported drugs |
| `stage3_signals.py` | PRR on the full dataset and after restriction to serious reports (OMOP reference set) or to one reporter type (reference pairs) |
| `faers_common.py` | Code lists, vocabulary lists, loading and the PRR |

## Reference files

- `reference/omop_reference_set.csv`: the OMOP reference set of Ryan et al. (2013), with columns
  `drug`, `outcome`, `label` (`positive` or `negative`) and `outcome_meddra_terms` (MedDRA
  preferred terms of the outcome, separated by `|`).
- `reference/drug_reaction_pairs.csv`: 20 drug-reaction pairs with a labelled warning or safety
  communication and 10 pairs without a known association, each with its source.

## Definitions and parameters

| Quantity | Value | Where |
|---|---|---|
| Signal | PRR >= 2, chi-squared >= 4, at least 3 cases (Evans et al. 2001) | `faers_common.py` |
| Drug matching | exact match on the reported product name, upper-cased | `faers_common.py` |
| Country | codes outside ISO 3166-1, such as `EU`, are treated as missing | `faers_common.py` |
| Placeholder values, uninformative indications, non-drug terms | fixed lists | `faers_common.py` |
| Age likely in years | unit months with value 18-100, unit days with value 18-120 | `stage1_audit.py` |
| Drugs in drug-level statistics | suspect in at least 500 reports | `stage2_origins.py` |
| Terms compared between reporter types | used at least 100 times by consumers and by physicians | `stage2_origins.py` |
| Concentration | more than 30% of reports in one month; more than 90% from one reporter type | `stage2_origins.py` |
| Population | World Bank and UN estimates in millions, rounded | `stage2_origins.py` |
| Reference pair evaluated | drug in at least 10 reports (seriousness) or 30 reports per reporter type | `stage3_signals.py` |

Requirements: `pandas`, `numpy`, `scipy`, `pyarrow`, `duckdb`, `tabulate`.
