# How Healthy Is Our Health Data?

Code for the paper *How Healthy Is Our Health Data? An Empirical Analysis of Real-World Medical
Data Quality Across Modalities*.

Each dataset is analysed in three stages:

1. **Exploratory audit**: checks along eight data quality dimensions (conformance, completeness,
   consistency, plausibility, uniqueness, timeliness, representativeness, informativeness). The
   questions asked of each dataset are listed in [`docs/audit_questions.md`](docs/audit_questions.md).
2. **Origin analysis**: how the deviations found in the audit relate to the way the data were
   generated, selected and prepared.
3. **Downstream impact**: one representative analysis per domain, repeated under the conditions
   identified in the first two stages.

![Overview of the three analysis stages](docs/methodology_visual.png)


## Contents

| Folder | Datasets | Stage 2 findings | Stage 3 analysis |
|---|---|---|---|
| [`pharmacovigilance/`](pharmacovigilance) | FAERS (openFDA drug adverse event reports) | P1 to P5 | Disproportionality signals (PRR) under report selection |
| [`medical_imaging/`](medical_imaging) | ISIC 2020, NIH ChestX-ray14 | I1 to I5 | Shortcut tests on a melanoma classifier (ISIC 2020) |
| [`microbiome/`](microbiome) | Human Microbiome Project (HMQCP v35) | M1 to M4 | Read-depth thresholds and longitudinal community change |
| [`operational_care/`](operational_care) | eICU-CRD | O3 to O5 | In-hospital mortality prediction |
| [`clinical_text/`](clinical_text) | MIMIC-IV-Note, CARMEN-I | T1 to T4 | Automated ICD coding from discharge summaries |

Every folder has its own README with the data source, the commands, a description of each script
and a table of all definitions and parameters. The scripts of a folder share one module
(`*_common.py`) and are otherwise independent; each writes a Markdown report to `reports/`.

## Data

No data are included. All datasets are available from their providers. MIMIC-IV, MIMIC-IV-Note,
eICU-CRD and CARMEN-I are distributed through PhysioNet under its access conditions (credentialed
access and a data use agreement for the MIMIC and eICU databases). The folder READMEs say which
files are needed.

## Setup

Python 3.10 or later.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`torch` and `torchvision` are only needed for the image features in
`medical_imaging/isic_prepare.py` and are not installed by `requirements.txt`.

## Running

The scripts are run from their folder, for example:

```
cd microbiome
python stage1_audit.py            --otu data/otu_table_psn_v35.txt --meta data/v35_map_uniquebyPSN.txt
python stage2_origins.py          --otu data/otu_table_psn_v35.txt --meta data/v35_map_uniquebyPSN.txt
python stage3_depth_thresholds.py --otu data/otu_table_psn_v35.txt --meta data/v35_map_uniquebyPSN.txt
```

`python <script> --help` lists the arguments of a script. Random seeds are fixed in the scripts
and stated in the folder READMEs.

## Licence

The code is released under the MIT licence (see [`LICENSE`](LICENSE)). The datasets are subject to
the terms of their providers.
