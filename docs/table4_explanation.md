# Justification of the assignments in Table 4

Table 4 summarises nine data quality properties across the five groups of datasets examined in this study. The assignments reflect how relevant each property is to these datasets and the analyses performed. They are not intended as general assessments of the medical domains or modalities. A property rated as not a primary concern may still be relevant to other uses of the same data. References such as P1 and O3 refer to findings in Section 5.

| Property | Pharmaco-vigilance | Operational | Imaging | Microbiome | Clinical Text |
|---|---|---|---|---|---|
| Instrument-driven data generation | Not primary | Dominant | Dominant | Dominant | Not primary |
| Uncontrolled vocabulary | Dominant | Secondary | Not primary | Not primary | Dominant |
| Unlabelled data | Dominant | Not primary | Not primary | Dominant | Secondary |
| Batch effects compound across sources | Dominant | Dominant | Dominant | Dominant | Secondary |
| Temporal leakage | Secondary | Dominant | Not primary | Not primary | Dominant |
| No exposure denominator | Dominant | Secondary | Dominant | Not primary | Not primary |
| Unstructured data | Secondary | Not primary | Dominant | Not primary | Dominant |
| Pseudo-completeness / sentinel encoding | Dominant | Dominant | Not primary | Secondary | Dominant |
| Long-tailed value distributions | Dominant | Secondary | Not primary | Dominant | Secondary |

## Generative mechanisms

### Instrument-driven data generation

- **Pharmacovigilance: not a primary concern.** The FAERS extract contains submitted reports. The observed issues mainly relate to how information is reported and recorded.
- **Operational: dominant.** MIMIC-IV and eICU-CRD contain measurements from clinical equipment. In eICU-CRD, some measurements differ substantially across hospitals, and vital signs sometimes repeat for long periods (Section 5.4.1).
- **Imaging: dominant.** ISIC images differ in resolution across sites, and the site can be predicted from image regions outside the lesion (I2). ChestX-ray14 also contains image acquisition artefacts.
- **Microbiome: dominant.** In HMP, sequencing depth differs across processing centres (M1), and one centre has a higher proportion of samples with unusual microbial composition (M3).
- **Clinical text: not a primary concern.** The main issues identified in MIMIC-IV-Note and CARMEN-I relate to documentation, annotation and de-identification rather than measurement equipment.

### Uncontrolled vocabulary

- **Pharmacovigilance: dominant.** Drug names in FAERS are entered as free text, and 16.1% of drug records have no standardised name. The use of drug names and reaction terms also varies across reports (P2, P4).
- **Operational: secondary.** The analysed clinical records are largely structured. However, measurements of the same laboratory variable can differ substantially across hospitals (Section 5.4.1).
- **Imaging: not a primary concern.** The analysed image labels and metadata mainly use predefined categories. The identified issues relate more to how labels and images were obtained than to variation in terminology.
- **Microbiome: not a primary concern.** HMP uses a reference taxonomy. Some names have changed since its release, but inconsistent naming within the dataset was not a main issue in our analyses.
- **Clinical text: dominant.** In CARMEN-I, the same term can receive different annotations depending on its context (T2). In MIMIC-IV-Note, diagnoses also differ in how explicitly they are named in the text (Section 5.5.3).

### Unlabelled data

- **Pharmacovigilance: dominant.** FAERS reports describe suspected adverse events but do not establish whether a drug caused an event. External reference sets were therefore used to evaluate safety signals.
- **Operational: not a primary concern.** In-hospital mortality is available as an outcome label for the eICU-CRD prediction cohort used in this study.
- **Imaging: not a primary concern.** The image classification analyses use existing diagnostic labels. The reliability and origin of these labels remain separate concerns.
- **Microbiome: dominant.** HMP provides observed microbial counts but no independent reference for the actual composition of each sample. It is therefore difficult to determine whether unusual samples reflect biological variation or technical issues (M3).
- **Clinical text: secondary.** Only 500 of the approximately 2,000 CARMEN-I documents have entity annotations. MIMIC-IV-Note can be linked to diagnosis codes, although these do not always agree with the text (T1).

## Inferential mechanisms

### Batch effects compound across sources

- **Pharmacovigilance: dominant.** In FAERS, country, reporter type and seriousness are associated (P1). For some drug–event pairs, the proportional reporting ratio (PRR) differs by up to 35-fold between physician and consumer reports.
- **Operational: dominant.** In eICU-CRD, 64 of 208 hospitals have a clinical table with less than 5% coverage. Missingness can therefore reflect differences in hospital reporting as well as patient care (O3, O5).
- **Imaging: dominant.** In ISIC, malignancy prevalence ranges from 0.14% to 7.1% across sites (I4). Adjusting the image features for site reduces model AUC from 0.780 to 0.733.
- **Microbiome: dominant.** In HMP, sequencing depth and visit number vary across processing centres (M1, M4). Filtering by sequencing depth changes which centres are represented and the estimated change between visits.
- **Clinical text: secondary.** Each of the two text datasets comes from one hospital. Differences within the datasets were observed across report types and annotated content (T2, T3; Section 5.5.1), but effects of combining hospitals were not examined.

### Temporal leakage

- **Pharmacovigilance: secondary.** FAERS reports for some drugs are concentrated in short periods (P3). This is relevant to time-based analyses, although temporal leakage itself was not evaluated in our study.
- **Operational: dominant.** In MIMIC-IV, some information becomes available later than its associated clinical event (O1). For example, a laboratory result may become available after a prediction cut-off, and diagnosis codes are assigned after discharge.
- **Imaging: not a primary concern.** The image classification task uses individual images and does not predict an outcome at a later time. Temporal leakage was not a main issue in this analysis.
- **Microbiome: not a primary concern.** The HMP analysis compares samples from two visits rather than predicting a later outcome from an earlier sample. Differences between visits and sequencing centres are addressed under batch effects.
- **Clinical text: dominant.** MIMIC-IV discharge summaries can contain information from the entire hospital stay. Using them for predictions at an earlier point in the stay could introduce temporal leakage. This risk was not tested in the ICD coding analysis.

### No exposure denominator

- **Pharmacovigilance: dominant.** FAERS contains adverse event reports but not the total number of patients who took each drug. The reports alone cannot be used to estimate how often an event occurs among patients exposed to the drug.
- **Operational: secondary.** In eICU-CRD, the patient cohort is known, but the reasons why some tests were performed and others were not are not always clear. Measurement availability is also associated with mortality (O5).
- **Imaging: dominant.** ISIC contains selected lesions rather than a defined population of all lesions or patients. Malignancy prevalence and confirmation methods differ across the included images (I1, I4), limiting the interpretation of dataset prevalence as population prevalence.
- **Microbiome: not a primary concern.** HMP has a defined study cohort and sampling plan. Incomplete follow-up is a separate issue (M2).
- **Clinical text: not a primary concern.** The MIMIC-IV discharge summaries used for ICD coding are linked to hospital admissions. Radiology notes without an admission ID are a separate issue, often related to outpatient care (T4).

## Cross-cutting properties

### Unstructured data

- **Pharmacovigilance: secondary.** FAERS contains coded fields alongside free-text fields, such as drug names and dosage descriptions. The original case narratives are not available in the analysed release.
- **Operational: not a primary concern.** The MIMIC-IV and eICU-CRD analyses mainly use structured numerical and categorical variables.
- **Imaging: dominant.** Several issues in ISIC and ChestX-ray14, such as ink markings and acquisition artefacts, require inspection or analysis of the images themselves rather than only their metadata.
- **Microbiome: not a primary concern.** The HMP release provides microbial counts and sample metadata in structured tables.
- **Clinical text: dominant.** MIMIC-IV-Note and CARMEN-I contain free text. Assessing documentation, annotations and missing content requires analysing the text itself.

### Pseudo-completeness / sentinel encoding

- **Pharmacovigilance: dominant.** Some FAERS dosage fields contain placeholders rather than usable values. Treating these as missing increases dosage missingness from 65.7% to 72.5%. Populated narrative fields also contain a template rather than the original narrative.
- **Operational: dominant.** In eICU-CRD, APACHE fields use −1 to indicate that a measurement was not taken. The standardised mortality ratio is 0.71 when these values are removed and 2.92 when they are retained as measurements.
- **Imaging: not a primary concern.** The imaging audits identified missing metadata and incomplete annotations, but placeholder values were not a main issue in the reported analyses.
- **Microbiome: secondary.** A zero count in HMP may indicate that a microbial type is absent or was not detected. The sample quality flags also provide limited information because they are constant where present.
- **Clinical text: dominant.** A section heading in a note does not guarantee that usable content is present. For example, the Social History section in MIMIC-IV discharge summaries is empty in 98.1% of cases, possibly in part due to de-identification (Section 5.5.1).

### Long-tailed value distributions

- **Pharmacovigilance: dominant.** FAERS contains many drug-name variants, including infrequent ones. Variation in drug naming is relevant to matching records to the correct drug and to the resulting safety signals (P4; Section 5.1.3).
- **Operational: secondary.** The availability of laboratory tests differs across eICU-CRD hospitals. The mortality analysis focuses on selected clinical measurements rather than infrequently recorded variables.
- **Imaging: not a primary concern.** The classification analyses use a limited set of diagnostic labels. Class imbalance and differences in label prevalence across sites were more relevant to the reported analyses.
- **Microbiome: dominant.** HMP microbial counts are sparse, with an average of 98.1% zero entries per sample. Sequencing depth varies considerably, and filtering by depth changes which samples remain in the analysis.
- **Clinical text: secondary.** The text datasets contain many diagnosis codes and entity strings with differing frequencies. The reported analyses focus on selected diagnoses and entity groups rather than on the rarest values.
