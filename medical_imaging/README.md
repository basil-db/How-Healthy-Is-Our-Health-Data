# Medical imaging: ISIC 2020 and NIH ChestX-ray14

Code for the imaging results: the Stage 1 audits and Stage 2 origin analyses of both datasets and
the Stage 3 shortcut tests on ISIC 2020.

## Data

The data are not redistributed.

- **ISIC 2020**: images and metadata of the ISIC 2020 Challenge collection from the ISIC Archive
  (<https://www.isic-archive.com>), for example with `isic-cli`. The metadata CSV has one row per
  image (`isic_id`, `patient_id`, `lesion_id`, `attribution`, `diagnosis_1`,
  `diagnosis_confirm_type`, `pixels_x`, `pixels_y`, ...); the images are `<isic_id>.jpg` in one folder.
- **NIH ChestX-ray14**: <https://nihcc.app.box.com/v/ChestXray-NIHCC>. One directory with
  `Data_Entry_2017_v2020.csv`, `BBox_List_2017.csv`, `train_val_list.txt`, `test_list.txt` and the
  image folders.

## Analyses

```
python isic_prepare.py --metadata data/isic/metadata.csv --image-dir data/isic --out-dir data/isic_derived
python isic_stage1_audit.py     --metadata data/isic/metadata.csv --measures data/isic_derived/isic_image_measures.csv
python isic_stage2_origins.py   --metadata data/isic/metadata.csv --measures data/isic_derived/isic_image_measures.csv
python isic_stage3_shortcuts.py --metadata data/isic/metadata.csv --measures data/isic_derived/isic_image_measures.csv \
                                --features data/isic_derived/isic_resnet18.npz
python cxr_stage1_audit.py   --data-dir data/chestxray14
python cxr_stage2_origins.py --data-dir data/chestxray14
```

Each analysis script writes a Markdown report to `reports/`.

| Script | Content |
|---|---|
| `isic_prepare.py` | One pass over the images: size, pixel hash, sharpness, brightness, clipping, ink share and corner statistics per image; ResNet-18 features (`--skip-resnet` to leave them out) |
| `isic_stage1_audit.py` | Vocabularies, missing values by site, within-patient and within-lesion consistency, resolution by site, blank, clipped and low-variance images, identical images, composition, diagnosis by confirmation method |
| `isic_stage2_origins.py` | I1 ink markings and malignancy within site; I2 site predicted from image corners; I4 malignancy prevalence by site |
| `isic_stage3_shortcuts.py` | Predicted malignancy at fixed diagnosis by ink marking, confirmation method and site; AUC with site means removed |
| `cxr_stage1_audit.py` | Label and metadata conformance, split lists, bounding boxes, chronic findings that disappear, labels in children, image sample (useful area, sharpness), `No Finding` subgroups |
| `cxr_stage2_origins.py` | I3 labels predicted from metadata and prevalence by pixel spacing; I5 official split with and without the bounding-box patients |
| `imaging_common.py` | Site names, label lists, loading, Wilson interval |

## Definitions and parameters

| Quantity | Value | Where |
|---|---|---|
| Ink marking | blue channel exceeds red and green by more than 25 in more than 0.1% of the pixels (image scaled to at most 512 pixels) | `imaging_common.py`, `isic_prepare.py` |
| Identical images | same MD5 of the pixels after resizing to 256 x 256 | `isic_prepare.py` |
| Sharpness | variance of the Laplacian in the central 512 x 512 pixels at full resolution | `isic_prepare.py` |
| Near-black or near-white pixel (ISIC) | grey level below 5 or above 250 | `isic_prepare.py` |
| Image corners | the four corners, 15% of each side | `isic_prepare.py` |
| Blank, clipped, low-variance image | mean grey level below 10 or above 245; more than 5% near-black or near-white pixels; Laplacian variance below 15 | `isic_stage1_audit.py` |
| Site classifier | gradient boosting (100 iterations, depth 5) on 8 corner statistics, one site against the rest, 5 folds grouped by patient, up to 1,000 images per site (`--corner-sample`), seed 42 | `isic_stage2_origins.py` |
| Site intervals | Wilson 95% | `imaging_common.py` |
| Features | ResNet-18 (ImageNet weights `IMAGENET1K_V1`), 512 values per image; centre crop to a square, 224 x 224 | `isic_prepare.py` |
| Probe | logistic regression (liblinear, C = 1, balanced class weights); 20% of patients held out, seed 0 (`--seed`); the patients are split anew among the images that have the field a test needs | `isic_stage3_shortcuts.py` |
| Site removal | each site's training-set mean subtracted from the features | `isic_stage3_shortcuts.py` |
| Groups reported | at least 5 held-out images | `isic_stage3_shortcuts.py` |
| Intervals (Stage 3) | 95% percentile bootstrap over patients, 1,000 resamples | `isic_stage3_shortcuts.py` |
| Chronic findings | Emphysema, Fibrosis, Hernia; counted once per patient and finding | `cxr_stage1_audit.py` |
| Children | age under 18 | `cxr_stage1_audit.py` |
| Image sample (ChestX-ray14) | 500 images (`--image-sample`), seed 42 | `cxr_stage1_audit.py` |
| Useful area | rectangle left after removing rows and columns with more than 90% of pixels below 10 or above 245 | `cxr_stage1_audit.py` |
| Metadata model | logistic regression on standardised age, sex, view position and pixel spacing; 5 folds grouped by patient; findings with at least 50 images in each class | `cxr_stage2_origins.py` |
| Pixel-spacing values compared | rounded to 4 decimals, at least 1% of all images and at least 200 images of the view | `cxr_stage2_origins.py` |

Requirements: `pandas`, `numpy`, `scipy`, `scikit-learn`, `opencv-python`, `tabulate`; `torch` and
`torchvision` for the ResNet-18 features.
