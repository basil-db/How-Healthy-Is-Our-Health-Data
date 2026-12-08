# Clinical text: MIMIC-IV-Note and CARMEN-I

Code for the clinical-text results: the Stage 1 audits and Stage 2 origin analyses of both corpora
and the Stage 3 automated ICD coding experiments on MIMIC-IV discharge summaries.

## Data

The data are not redistributed.

- **MIMIC-IV-Note** (v2.2) and **MIMIC-IV**: PhysioNet, credentialed access
  (<https://physionet.org/content/mimic-iv-note/>, <https://physionet.org/content/mimiciv/>).
  From the `note` module: `discharge.csv.gz`, `radiology.csv.gz`, `radiology_detail.csv.gz`.
  From the `hosp` module: `admissions.csv.gz`, `patients.csv.gz`, `diagnoses_icd.csv.gz`.
- **CARMEN-I** (v1.0.1): PhysioNet (<https://physionet.org/content/carmen-i/>). The unpacked
  `CARMEN-I` directory with `CARMEN1_mappings.tsv`, `txt/{masked,replaced}/` and
  `ann/{masked,replaced}/{anon,ner}/`.
- **Elixhauser Comorbidity Software Refined for ICD-10-CM**: the reference workbook
  `CMR-Reference-File-v<year>-<release>.xlsx` from AHRQ HCUP
  (<https://hcup-us.ahrq.gov/toolssoftware/comorbidityicd10/comorbidity_icd10.jsp>).

## Analyses

```
python carmen_stage1_audit.py   --carmen-root data/CARMEN-I
python carmen_stage2_origins.py --carmen-root data/CARMEN-I

python mimic_note_stage1_audit.py      --note-dir data/mimic-iv-note/note --hosp-dir data/mimic-iv/hosp
python mimic_note_stage2_origins.py    --note-dir data/mimic-iv-note/note --hosp-dir data/mimic-iv/hosp \
                                       --cmr data/CMR-Reference-File-v2026-1.xlsx
python mimic_note_stage3_icd_coding.py --note-dir data/mimic-iv-note/note --hosp-dir data/mimic-iv/hosp \
                                       --cmr data/CMR-Reference-File-v2026-1.xlsx
```

Each script writes a Markdown report to `reports/`. The two MIMIC audit scripts import the CSV
files into a DuckDB file on first use (`--db`, default `<note-dir>/mimic_note.duckdb`).

| Script | Content |
|---|---|
| `carmen_stage1_audit.py` | Mapping and file names, encoding, annotation offsets, checksums, missing files, masked against replaced version, strings with more than one entity label, dates and ages, identical files, composition of the annotated subset, entity labels, nesting, masking placeholders |
| `carmen_stage2_origins.py` | T2: context of strings with more than one label; unannotated occurrences of consistently labelled strings |
| `mimic_note_stage1_audit.py` | Keys and identifiers, missing values, section headings and empty sections, admissions without summary or diagnosis code, timestamps, identical notes, notes per patient, de-identification placeholders |
| `mimic_note_stage2_origins.py` | T1: codes that the discharge summary does not support and unsupported omissions (confident learning), comorbidities coded again at later admissions of the same patient; T3: radiology reports shared between patients, by examination; T4: reports without `hadm_id`, key uniqueness and `note_seq` with and without them |
| `mimic_note_stage3_icd_coding.py` | Coding intensity: one classifier per Elixhauser measure, AUC by code count, age and length of stay, joint regression of the errors. Diagnosis position: one classifier per ICD-10 code, recall by position in the code list |
| `text_common.py` | Report output, CARMEN-I file and annotation loading, MIMIC database import, comorbidity workbook |

## Definitions and parameters

| Quantity | Value | Where |
|---|---|---|
| Annotated string | annotation text, stripped and lower-cased | `text_common.py` |
| Discontinuous annotations | kept as their outer span; not compared with the text | `text_common.py`, `carmen_stage1_audit.py` |
| Numeric date (CARMEN-I) | `d/m/yyyy` with `/`, `-` or `.`, four-digit year 1900 to 2099, one part at most 12 and the other at most 31 | `carmen_stage1_audit.py` |
| Identical texts | equal after lower-casing and collapsing whitespace | `carmen_stage1_audit.py`, `text_common.py` |
| Token | `\w+` or a single punctuation character | `text_common.py` |
| Strings examined for context | more than one label and at least 8 mentions | `carmen_stage2_origins.py` |
| Context of a label | the words within 6 words before and after its mentions (lower-cased `\w+`) | `carmen_stage2_origins.py` |
| Similar contexts | largest Jaccard index between the contexts of two labels above 0.30 | `carmen_stage2_origins.py` |
| Consistently labelled string | at least 5 mentions in the other half of the reports, at least 95% of them with one label, the same label and share in the whole corpus, at least 5 characters | `carmen_stage2_origins.py` |
| Halves | SHA-256 of the report name (report type and number for sectioned reports), first 8 bytes modulo 2 | `carmen_stage2_origins.py` |
| Unannotated occurrence | token-sequence match (NFKC, case-folded, longest first) without any overlapping annotation; rate over unannotated plus identically annotated occurrences; Wilson 95% interval | `carmen_stage2_origins.py` |
| Section (MIMIC) | heading at the start of a line followed by a colon, case ignored; first occurrence per note | `mimic_note_stage1_audit.py` |
| Empty section | no letter or digit between the heading and the next heading of another listed section (for discharge summaries also `Attending` and `Facility`) | `mimic_note_stage1_audit.py` |
| Confident learning (T1) | the 50 most frequent ICD-10 codes among admissions with a discharge summary; TF-IDF and logistic regression as in Stage 3; out-of-fold probabilities from 5-fold cross-validation over admissions, seed 0 (`--sample`, 0 = all) | `mimic_note_stage2_origins.py` |
| Note confidently for / against a code | probability at or above the mean probability of the admissions with the code / one minus the probability at or above its mean over the admissions without the code | `mimic_note_stage2_origins.py` |
| Later admissions (T1) | admissions with ICD-10 codes after the first one at which a code of the Elixhauser measure is recorded, ordered by `admittime`; measures with at least 30 patients | `mimic_note_stage2_origins.py` |
| Report shared between patients | same text (lower-cased, whitespace collapsed) in reports of at least two patients | `text_common.py`, `mimic_note_stage2_origins.py` |
| Examination | `exam_name` rows of `radiology_detail` | `mimic_note_stage2_origins.py` |
| Admissions (Stage 3) | discharge summaries with at least one ICD-10 code, notes of one admission concatenated; random sample of 20,000 (`--sample`, 0 = all), seed 0 | `mimic_note_stage3_icd_coding.py` |
| Model | TF-IDF (unigrams and bigrams, at least 5 documents, 50,000 features, sublinear term frequency, accents stripped) and logistic regression (liblinear, C = 1) per label | `mimic_note_stage3_icd_coding.py` |
| Split | 25% of the patients held out; for the diagnosis-position analysis a further 20% of the remaining patients for validation | `mimic_note_stage3_icd_coding.py` |
| Comorbidity measures | the 38 AHRQ Elixhauser measures; modelled with at least 50 positive admissions in the sample and 20 in training | `mimic_note_stage3_icd_coding.py` |
| Code count, age, length of stay | ICD-10 rows of the admission; `anchor_age`; discharge minus admission time | `mimic_note_stage3_icd_coding.py` |
| AUC by group | 10 quantile groups (`--bins`); mean over the measures with at least 5 positives and one negative in the group | `mimic_note_stage3_icd_coding.py` |
| Joint regression | logistic regression (C = 1) of false positives and of false negatives on standardised code count, age and length of stay with an indicator per measure; predictions at the F1-optimal threshold from 3-fold cross-validation on the training admissions | `mimic_note_stage3_icd_coding.py` |
| Diagnosis sections | sections titled as diagnosis lists are removed from the notes before the diagnosis-position analysis | `mimic_note_stage3_icd_coding.py` |
| ICD-10 codes modelled | the 150 most frequent codes with at least 100 training admissions; threshold with the best F1 on the validation patients (0.5 with fewer than 5 validation positives) | `mimic_note_stage3_icd_coding.py` |
| Position | `seq_num`, earliest per admission and code; groups 1, 2, 3, 4-5, 6-10, 11-20, 21+ | `mimic_note_stage3_icd_coding.py` |
| Primary against late | position 1 against position 5 or later, codes with at least 5 held-out instances of each | `mimic_note_stage3_icd_coding.py` |
| Intervals (Stage 3) | 95% percentile bootstrap over patients, 1,000 resamples (`--n-boot`) | `mimic_note_stage3_icd_coding.py` |

Requirements: `pandas`, `numpy`, `scipy`, `scikit-learn`, `duckdb`, `tabulate`, `openpyxl`.
