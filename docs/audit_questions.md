# Audit questions per data quality dimension

Questions asked of each dataset in the Stage 1 exploratory audit, by dimension. Every question corresponds to an entry in the report written by the dataset's Stage 1 script. A dataset is absent from a dimension when no check of that dimension was applied to it.

| Dataset | Script |
|---|---|
| FAERS (openFDA) | `pharmacovigilance/stage1_audit.py` |
| ISIC 2020 | `medical_imaging/isic_stage1_audit.py` |
| NIH ChestX-ray14 | `medical_imaging/cxr_stage1_audit.py` |
| HMP (HMQCP v35) | `microbiome/stage1_audit.py` |
| eICU-CRD | `operational_care/eicu_stage1_audit.py` |
| MIMIC-IV-Note | `clinical_text/mimic_note_stage1_audit.py` |
| CARMEN-I | `clinical_text/carmen_stage1_audit.py` |

## Conformance

Values, relations, and computed fields comply with specified formats, schemas, and constraints.

**FAERS (openFDA)**

- Do the coded report, drug and reaction fields contain only documented codes?
- Are the country fields valid ISO 3166-1 codes?
- With what precision are dates recorded (year, month or day)?
- Is the age unit plausible for the age value, or are ages coded in months or days likely to be years?
- Does the drug-name field contain non-pharmaceutical entries or dose information?
- Does every drug and reaction record belong to a report, and does every report have a drug, a suspect drug and a reaction?

**ISIC 2020**

- Do image identifiers follow the pattern `ISIC_` plus seven digits?
- Do the coded metadata fields use only the documented vocabulary?
- Is `age_approx` a multiple of five, and how often is it 0?
- Can every image file be read, and does its size match `pixels_x` and `pixels_y`?

**NIH ChestX-ray14**

- Do all labels belong to the 14 findings or `No Finding`, and is `No Finding` ever combined with a finding?
- Which values occur in `Patient Gender` and `View Position`?
- Are ages between 0 and 120 years?
- Does every image name start with its patient identifier?
- Are the released images 1024 x 1024 pixels and single-channel (random sample)?

**HMP (HMQCP v35)**

- Are the required metadata columns present?
- Are sample identifiers nine-digit numbers in the OTU table and in the metadata?
- Are all counts numeric, non-negative integers?
- Do the body-site labels belong to the 18 HMP sites?
- Are taxonomy strings well formed, to which rank is each OTU assigned, and how many OTUs belong to phyla that have since been renamed?

**eICU-CRD**

- How often do the APACHE physiology variables hold the value -1 (not measured)?
- Are laboratory results numeric?
- Is age numeric or `> 89`?
- Do all stay identifiers in the clinical tables have a row in `patient`?

**MIMIC-IV-Note**

- Do both note files have the documented columns?
- Is `note_id` unique within and across the files, and composed of subject, note type and sequence number?
- Does each `hadm_id` belong to one patient?
- Is the key (`subject_id`, `hadm_id`, `note_seq`) unique?
- Do all `subject_id` and `hadm_id` values exist in MIMIC-IV?
- Which note types occur?

**CARMEN-I**

- Does the mapping file have the documented columns, language codes and annotation flags?
- Do file names follow the naming scheme and the documented section names?
- Are the text files valid UTF-8?
- Does the replaced version still contain masking placeholders?
- Do the annotation offsets reproduce the annotated text in both versions and both layers?
- Do the clinical entity labels belong to the documented set?
- Do the files match the released SHA-256 checksums?

## Completeness

Expected data elements are present and missingness is quantified and characterised.

**FAERS (openFDA)**

- How often is each report-level and drug-level field missing?
- How often are sex, age and weight all missing?
- How many populated values are placeholders?
- Which fields are missing together?
- Does missingness differ by reporter type, source country, seriousness and drug role?
- Is missingness associated with other properties of the report?

**ISIC 2020**

- How often is each metadata field missing, overall and by contributing site?

**NIH ChestX-ray14**

- Do any metadata fields have missing values?
- Is every image in exactly one of the official split lists?
- By how much were the images downscaled from their original size?
- How many images, patients and findings have bounding boxes?
- Does every metadata row have an image file?

**HMP (HMQCP v35)**

- How many samples have both sequence data and metadata, and what characterises those with only one of them (identifier range, read depth, visit)?
- Which metadata columns have missing values?
- How many visits and body sites does each subject contribute, and does this differ by sex?
- How many samples have fewer than 1,000 reads or none, and how sparse are the count vectors?
- How often are the quality flags missing, and do samples with missing flags differ in read depth?

**eICU-CRD**

- How often is each field of `patient` missing?
- What share of stays has at least one row in each clinical table?
- What share of stays has an APACHE mortality prediction?

**MIMIC-IV-Note**

- How often is each column missing, and how many notes have empty text?
- Which sections of the note template are present, and which are present but empty?
- What share of admissions has a discharge summary, and how many have more than one?
- How many admissions have no diagnosis code?

**CARMEN-I**

- Is every file of the mapping present as text and as annotation in both versions, and are there files that the mapping does not list?
- Are any text files empty?

## Consistency

No logical contradictions, rule violations, or inadmissible value combinations within or across records.

**ISIC 2020**

- Do patients have more than one recorded sex, or lesions more than one patient?
- Do images of the same lesion carry different diagnoses?
- Do patients have both age 0 and a non-zero age?
- How does image resolution differ between contributing sites?

**NIH ChestX-ray14**

- Do patients have more than one recorded gender, and how far do their ages spread?
- Do chronic findings (emphysema, fibrosis, hernia) disappear at a later follow-up of the same patient?

**eICU-CRD**

- Do the hospital medians of the same laboratory test differ in a way that points to different units?

**MIMIC-IV-Note**

- Is `storetime` ever earlier than `charttime`?
- Do note times fall within the linked admission?
- Does `note_seq` follow the order of `charttime` within an admission?

**CARMEN-I**

- Do the masked and the replaced version carry the same sequence of de-identification labels?
- Do de-identified spans overlap clinical entity annotations?
- Is the same string annotated with more than one entity label, how many mentions and files does this affect, and which label pairs are involved?

## Plausibility

Values fall within clinically or statistically expected ranges and distributions.

**FAERS (openFDA)**

- Are ages and weights within plausible ranges?
- How many drugs and reactions does a report list?
- Does the receipt date precede the receive date?
- Does treatment end before it starts, and how often is its duration zero days?

**ISIC 2020**

- Are images nearly black or nearly white, or clipped in the shadows or highlights?
- Are images unusually blurred (variance of the Laplacian)?

**NIH ChestX-ray14**

- How many images are of children, and how does label prevalence differ between children and adults?
- How much of each sampled image is useful area, and how sharp is it?

**eICU-CRD**

- How often is one vital-sign value repeated over a long run of readings?
- Does the standardised mortality ratio change when stays with -1 entries are included, by APACHE version?
- Are there hospitals without a recorded death?

**MIMIC-IV-Note**

- Are `charttime` and `storetime` recorded to the day only?
- How long are the notes?
- Do notes contain the Unicode replacement character?

**CARMEN-I**

- Which calendar years occur in the dates of the replaced version?
- Which patient ages occur in the replaced version?

## Uniqueness

Records and identifiers are free of unwarranted duplicates.

**FAERS (openFDA)**

- Do reports share a `safetyreportid`, carry a version above 1 or reference a duplicate?
- What share of drug records does openFDA map to a substance, and do unmapped records still name an active substance?
- Is the same drug name mapped in some records and unmapped in others?
- How many distinct drug names remain after normalisation?

**ISIC 2020**

- Are image identifiers unique?
- Do different images have identical pixels, do they belong to the same patient and lesion, and do they carry the same diagnosis?

**NIH ChestX-ray14**

- Are image names and metadata rows unique?
- Do patients appear in both the train/validation and the test list?

**HMP (HMQCP v35)**

- Are sample identifiers and metadata rows unique?
- Do different samples have identical count vectors?

**eICU-CRD**

- Are stay identifiers unique, and how many patients have more than one stay?
- Do laboratory rows repeat the same stay, time, test and result?

**MIMIC-IV-Note**

- How many notes share their text with another note, in how many groups, and within one patient or across patients?

**CARMEN-I**

- Do different files have the same text?

## Timeliness

Data are sufficiently current or temporally appropriate for the intended use.

**FAERS (openFDA)**

- Which period do the receive dates cover, and how are the reports distributed over years and months?

**eICU-CRD**

- In which years were the patients discharged?
- Do laboratory and vital-sign records fall before unit admission or after unit discharge?

**MIMIC-IV-Note**

- How long after `charttime` are notes stored?

## Representativeness

Data reflect the target population in variety, depth, and class balance.

**FAERS (openFDA)**

- From which countries and reporter types do the reports come?
- How concentrated are the drug records on the most frequent drug names?

**ISIC 2020**

- How are the images distributed over contributing sites, sex, anatomical site and skin type?
- How detailed is the recorded diagnosis of malignant images?

**NIH ChestX-ray14**

- How many images does each patient contribute?
- How are the images distributed over age groups and labels?
- Which demographic fields are available?

**HMP (HMQCP v35)**

- How many samples and how many reads does each body site have?

**eICU-CRD**

- How many hospitals contribute, and how are the stays distributed over them?
- For how many hospitals is a clinical table empty or nearly empty?

**MIMIC-IV-Note**

- How many patients have notes, how many notes does a patient have, and how many patients appear in only one of the two files?
- What share of the notes of each type has no admission (`hadm_id`)?

**CARMEN-I**

- How do the files with clinical entity annotations compare with the whole corpus by report type, section, language and length?
- How is language distributed over the report types?

## Informativeness

Features are understandable, non-redundant, and relevant to the analytical task.

**FAERS (openFDA)**

- How often is the narrative populated, and how often is it only the release template?
- How often is the indication populated, uninformative or a placeholder, and does a reaction term repeat the indication?
- How often is the dosage text missing, a placeholder or without a number?
- How many of seven key elements does a report contain (report quality score)?

**ISIC 2020**

- How does the diagnosis relate to the confirmation method?
- How many images does each patient contribute?

**NIH ChestX-ray14**

- Which images carry `No Finding`, and how do they differ in view position and age?
- How many findings does an image carry?

**HMP (HMQCP v35)**

- Which metadata columns, including the quality flags, hold a single value?

**eICU-CRD**

- How many stays have a `note` record, and how much distinct text do these records contain?

**MIMIC-IV-Note**

- How many de-identification placeholders does a note contain?

**CARMEN-I**

- How are the mentions distributed over the entity labels?
- How often are entities nested in an entity of the same or of another label?
- How many masking placeholders does the masked version contain, and of which kind?
