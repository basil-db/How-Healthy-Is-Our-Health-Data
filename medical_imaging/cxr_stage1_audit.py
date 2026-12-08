"""Stage 1: data quality audit of NIH ChestX-ray14."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from imaging_common import CXR_DISEASES, CXR_NO_FINDING, Report, has_label, load_cxr_metadata, pct

RELEASE_SIZE = 1024
CHRONIC_LABELS = ["Emphysema", "Fibrosis", "Hernia"]
ADULT_AGE = 18
MAX_AGE = 120
IMAGE_SAMPLE = 500
SEED = 42
DARK, BRIGHT = 10, 245
BORDER_SHARE = 0.9


def conformance(rep, df):
    rep.h2("Conformance")
    rep.stat("Images", f"{len(df):,}")
    rep.stat("Patients", f"{df['Patient ID'].nunique():,}")
    unknown = sorted(set().union(*df["labels"]) - set(CXR_DISEASES) - {CXR_NO_FINDING})
    rep.stat("Labels outside the 14 findings and `No Finding`", unknown or "none")
    rep.stat("`No Finding` together with a finding", int((has_label(df, CXR_NO_FINDING) & (df["labels"].map(len) > 1)).sum()))
    rep.stat("`Patient Gender` values", df["Patient Gender"].value_counts(dropna=False).to_dict())
    rep.stat("`View Position` values", df["View Position"].value_counts(dropna=False).to_dict())
    rep.stat(f"Age missing, negative or above {MAX_AGE}", f"{int((~df['age'].between(0, MAX_AGE)).sum())} (maximum {df['age'].max():.0f})")
    prefix = df["Image Index"].str.split("_").str[0].astype(int)
    rep.stat("`Image Index` not starting with the `Patient ID`", int((prefix != df["Patient ID"]).sum()))


def completeness(rep, df, split, boxes):
    rep.h2("Completeness")
    missing = df.drop(columns=["age", "labels"]).isna().sum()
    rep.stat("Metadata fields with missing values", missing[missing > 0].to_dict() or "none")
    listed = split["train_val"] | split["test"]
    rep.stat("Images in neither split list", int((~df["Image Index"].isin(listed)).sum()))
    rep.stat("Images in both split lists", len(split["train_val"] & split["test"]))
    rep.stat("Original size relative to the released 1024 pixels",
             f"width {(df['original_width'] / RELEASE_SIZE).mean():.2f}x, height {(df['original_height'] / RELEASE_SIZE).mean():.2f}x (means)")
    annotated = df[df["Image Index"].isin(boxes["Image Index"])]
    rep.stat("Bounding boxes", f"{len(boxes):,}")
    rep.stat("Images with a bounding box", pct(len(annotated), len(df)))
    rep.stat("Patients with a bounding box", pct(annotated["Patient ID"].nunique(), df["Patient ID"].nunique()))
    rep.stat("Findings with bounding boxes", f"{boxes['Finding Label'].nunique()} of {len(CXR_DISEASES)}")


def consistency(rep, df):
    rep.h2("Consistency")
    rep.stat("Patients with more than one recorded gender", int((df.groupby("Patient ID")["Patient Gender"].nunique() > 1).sum()))
    spread = df.groupby("Patient ID")["age"].agg(lambda a: a.max() - a.min())
    rep.stat("Age range within patient", f"median {spread.median():.0f}, maximum {spread.max():.0f} years")
    ordered = df.sort_values(["Patient ID", "Follow-up #"], kind="stable")
    rows = []
    for label in CHRONIC_LABELS:
        present = has_label(ordered, label)
        seen_before = present.groupby(ordered["Patient ID"]).cummax() & ~present
        rows.append({"label": label, "patients with the label": int(present.groupby(ordered["Patient ID"]).any().sum()),
                     "labelled, then not labelled at a later follow-up": int(seen_before.groupby(ordered["Patient ID"]).any().sum())})
    rep.text("Chronic findings that disappear at a later follow-up of the same patient:")
    table = pd.DataFrame(rows)
    rep.table(table, index=False)
    rep.stat("Total", int(table.iloc[:, 2].sum()))


def plausibility(rep, df):
    rep.h2("Plausibility")
    children, adults = df[df["age"].between(0, ADULT_AGE - 1)], df[df["age"].between(ADULT_AGE, MAX_AGE)]
    rep.stat(f"Images of patients under {ADULT_AGE}", pct(len(children), len(df)))
    table = pd.DataFrame({f"% under {ADULT_AGE}": [100 * has_label(children, d).mean() for d in CXR_DISEASES],
                          "% adults": [100 * has_label(adults, d).mean() for d in CXR_DISEASES]}, index=CXR_DISEASES).round(2)
    rep.text("Label prevalence in children and adults:")
    rep.table(table)


def border(gray, axis):
    """Rows (axis 1) or columns (axis 0) that are almost entirely near black or near white."""
    return ((gray < DARK).mean(axis=axis) > BORDER_SHARE) | ((gray > BRIGHT).mean(axis=axis) > BORDER_SHARE)


def image_checks(rep, df, image_dir, n, rng):
    rep.h2("Image sample")
    paths = {p.name: p for p in Path(image_dir).rglob("*.png")}
    names = [name for name in df["Image Index"] if name in paths]
    rep.stat("Metadata rows without an image file", pct(len(df) - len(names), len(df)))
    rows = []
    for name in rng.choice(names, size=min(n, len(names)), replace=False):
        raw = cv2.imread(str(paths[name]), cv2.IMREAD_UNCHANGED)
        gray = cv2.imread(str(paths[name]), cv2.IMREAD_GRAYSCALE)
        kept_rows, kept_cols = np.flatnonzero(~border(gray, 1)), np.flatnonzero(~border(gray, 0))
        useful = (np.ptp(kept_rows) + 1) * (np.ptp(kept_cols) + 1) / gray.size if len(kept_rows) and len(kept_cols) else 0.0
        rows.append({"image": name, "width": gray.shape[1], "height": gray.shape[0], "channels": 1 if raw.ndim == 2 else raw.shape[2],
                     "useful area %": 100 * useful, "laplacian variance": cv2.Laplacian(gray, cv2.CV_64F).var()})
    sample = pd.DataFrame(rows)
    rep.stat("Images sampled", len(sample))
    rep.stat("Not 1024 x 1024", int(((sample["width"] != RELEASE_SIZE) | (sample["height"] != RELEASE_SIZE)).sum()))
    rep.stat("Not single-channel", int((sample["channels"] != 1).sum()))
    rep.text(f"Useful area: rectangle left after removing rows and columns in which more than {100 * BORDER_SHARE:.0f}% of the "
             f"pixels are below {DARK} or above {BRIGHT}. Laplacian variance: whole image.")
    rep.table(sample[["useful area %", "laplacian variance"]].describe(percentiles=[0.01, 0.05, 0.5]).round(1))
    rep.text("Smallest useful area and lowest Laplacian variance:")
    rep.table(pd.concat([sample.nsmallest(5, "useful area %"), sample.nsmallest(5, "laplacian variance")])
              [["image", "useful area %", "laplacian variance"]].round(1), index=False)


def uniqueness(rep, df, split):
    rep.h2("Uniqueness")
    rep.stat("Duplicate `Image Index`", int(df["Image Index"].duplicated().sum()))
    rep.stat("Duplicate metadata rows", int(df.drop(columns=["labels"]).duplicated().sum()))
    patients = {k: set(df.loc[df["Image Index"].isin(v), "Patient ID"]) for k, v in split.items()}
    rep.stat("Patients in both the train/validation and the test list", len(patients["train_val"] & patients["test"]))


def representativeness(rep, df):
    rep.h2("Representativeness")
    per_patient = df.groupby("Patient ID").size()
    rep.stat("Images per patient", f"mean {per_patient.mean():.1f}, median {per_patient.median():.0f}, maximum {per_patient.max()}")
    ages = pd.cut(df["age"], [0, 18, 40, 60, 80, MAX_AGE + 1], right=False).value_counts(sort=False)
    rep.table((100 * ages / len(df)).round(1).rename("% of images").rename_axis("age").to_frame())
    prevalence = pd.Series({label: 100 * has_label(df, label).mean() for label in [CXR_NO_FINDING] + CXR_DISEASES})
    rep.table(prevalence.round(2).rename("% of images").rename_axis("label").to_frame())
    rep.stat("Demographic fields", "age and gender only")


def informativeness(rep, df):
    rep.h2("Informativeness")
    ordered = df.sort_values(["Patient ID", "Follow-up #"], kind="stable")
    clear = has_label(ordered, CXR_NO_FINDING)
    previous_finding = (~clear).groupby(ordered["Patient ID"]).shift(fill_value=False)
    ever_finding = (~clear).groupby(ordered["Patient ID"]).transform("any")
    group = np.select([clear & previous_finding, clear & ~ever_finding, clear], ["directly after an image with a finding",
                      "patient never has a finding", "other"], default="")
    table = ordered[clear].groupby(group[clear.to_numpy()]).agg(images=("Image Index", "size"),
                                                                 ap=("View Position", lambda v: 100 * (v == "AP").mean()),
                                                                 age=("age", "mean")).round(1)
    rep.text("`No Finding` images:")
    rep.table(table.rename(columns={"ap": "% AP view", "age": "mean age"}).rename_axis("`No Finding` image"))
    rep.table(df["labels"].map(lambda s: len(s - {CXR_NO_FINDING})).value_counts().sort_index().rename("images")
              .rename_axis("findings per image").to_frame())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True, help="directory with Data_Entry_2017_v2020.csv, BBox_List_2017.csv, "
                                                      "train_val_list.txt, test_list.txt and the image folders")
    ap.add_argument("--out", default="reports/cxr_stage1_audit.md")
    ap.add_argument("--image-sample", type=int, default=IMAGE_SAMPLE)
    args = ap.parse_args()

    data = Path(args.data_dir)
    df = load_cxr_metadata(data / "Data_Entry_2017_v2020.csv")
    boxes = pd.read_csv(data / "BBox_List_2017.csv")
    split = {k: set((data / f"{k}_list.txt").read_text().split()) for k in ("train_val", "test")}

    rep = Report()
    rep.h1("Stage 1: audit of NIH ChestX-ray14")
    conformance(rep, df)
    completeness(rep, df, split, boxes)
    consistency(rep, df)
    plausibility(rep, df)
    image_checks(rep, df, data, args.image_sample, np.random.default_rng(SEED))
    uniqueness(rep, df, split)
    representativeness(rep, df)
    informativeness(rep, df)
    rep.save(args.out)


if __name__ == "__main__":
    main()
