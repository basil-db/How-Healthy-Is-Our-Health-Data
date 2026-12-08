"""Stage 2: origins of the deviations found in NIH ChestX-ray14 (mechanisms I3 and I5)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from imaging_common import CXR_DISEASES, CXR_NO_FINDING, Report, has_label, load_cxr_metadata, pct

FEATURE_SETS = {"all four": ["age", "male", "ap", "spacing"], "age": ["age"], "sex": ["male"], "view position": ["ap"],
                "pixel spacing": ["spacing"], "view position and pixel spacing": ["ap", "spacing"]}
N_FOLDS = 5
MIN_CLASS = 50
MIN_CLUSTER_SHARE = 0.01
MIN_CLUSTER_VIEW = 200


def labels_from_metadata(rep, df):
    rep.h2("I3: labels predicted from metadata alone")
    data = df[df["age"].notna() & df["pixel_spacing_x"].notna()].reset_index(drop=True)
    X = pd.DataFrame({"age": data["age"], "male": (data["Patient Gender"] == "M").astype(int),
                      "ap": (data["View Position"] == "AP").astype(int), "spacing": data["pixel_spacing_x"]})
    folds = list(GroupKFold(n_splits=N_FOLDS).split(X, groups=data["Patient ID"]))
    rows = []
    for label in CXR_DISEASES:
        y = has_label(data, label).to_numpy().astype(int)
        if min(y.sum(), len(y) - y.sum()) < MIN_CLASS:
            continue
        row = {"label": label, "% of images": round(100 * y.mean(), 2)}
        for name, columns in FEATURE_SETS.items():
            scores = []
            for train, test in folds:
                scaler = StandardScaler().fit(X.loc[train, columns])
                model = LogisticRegression(max_iter=200, C=1.0).fit(scaler.transform(X.loc[train, columns]), y[train])
                scores.append(roc_auc_score(y[test], model.predict_proba(scaler.transform(X.loc[test, columns]))[:, 1]))
            row[name] = round(np.mean(scores), 3)
        rows.append(row)
    rep.text(f"Mean AUC of a logistic regression over {N_FOLDS} folds grouped by patient; features: patient age, sex, "
             f"view position and pixel spacing.")
    rep.table(pd.DataFrame(rows).sort_values("all four", ascending=False), index=False)

    spacing = df["pixel_spacing_x"].round(4)
    common = spacing.value_counts()
    common = common[common >= MIN_CLUSTER_SHARE * spacing.notna().sum()].index
    rep.text(f"Label prevalence across pixel-spacing values within one view position (values covering at least "
             f"{100 * MIN_CLUSTER_SHARE:.0f}% of all images and at least {MIN_CLUSTER_VIEW} images of the view):")
    for view in ["PA", "AP"]:
        part = df[(df["View Position"] == view) & spacing.isin(common)]
        sizes = spacing[part.index].value_counts()
        clusters = sizes[sizes >= MIN_CLUSTER_VIEW].index
        if len(clusters) < 2:
            continue
        part = part[spacing[part.index].isin(clusters)]
        rates = pd.DataFrame({label: 100 * has_label(part, label).groupby(spacing[part.index]).mean() for label in CXR_DISEASES}).T
        summary = pd.DataFrame({"lowest %": rates.min(axis=1), "highest %": rates.max(axis=1)}).round(2)
        summary["ratio"] = (rates.max(axis=1) / rates.min(axis=1)).round(1)
        rep.text(f"{view} view, {len(clusters)} pixel-spacing values, {len(part):,} images:")
        rep.table(summary.sort_values("ratio", ascending=False))


def profile(df):
    out = {"images": len(df), "patients": df["Patient ID"].nunique(), "images per patient": len(df) / df["Patient ID"].nunique(),
           "% PA view": 100 * (df["View Position"] == "PA").mean(), "% male": 100 * (df["Patient Gender"] == "M").mean(),
           "mean age": df["age"].mean(), f"% {CXR_NO_FINDING}": 100 * has_label(df, CXR_NO_FINDING).mean()}
    out.update({f"% {label}": 100 * has_label(df, label).mean() for label in CXR_DISEASES})
    return pd.Series(out)


def official_split(rep, df, split, boxes):
    rep.h2("I5: official train/validation and test split")
    train, test = df[df["Image Index"].isin(split["train_val"])], df[df["Image Index"].isin(split["test"])]
    annotated = set(df.loc[df["Image Index"].isin(boxes["Image Index"]), "Patient ID"])
    rep.stat("Patients with a bounding box", len(annotated))
    rep.stat("of these, in the test list", len(annotated & set(test["Patient ID"])))
    rep.stat("of these, in the train/validation list", len(annotated & set(train["Patient ID"])))
    rep.stat("Test images of patients with a bounding box", pct(int(test["Patient ID"].isin(annotated).sum()), len(test)))
    table = pd.DataFrame({"train/validation": profile(train), "test": profile(test),
                          "test without bounding-box patients": profile(test[~test["Patient ID"].isin(annotated)])})
    rep.table(table.round(2))
    rows = [f"% {label}" for label in CXR_DISEASES]
    for column in table.columns[1:]:
        rep.stat(f"Findings more common in `{column}` than in train/validation",
                 f"{int((table.loc[rows, column] > table.loc[rows, 'train/validation']).sum())} of {len(rows)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True, help="directory with Data_Entry_2017_v2020.csv, BBox_List_2017.csv, "
                                                      "train_val_list.txt and test_list.txt")
    ap.add_argument("--out", default="reports/cxr_stage2_origins.md")
    args = ap.parse_args()

    data = Path(args.data_dir)
    df = load_cxr_metadata(data / "Data_Entry_2017_v2020.csv")
    split = {k: set((data / f"{k}_list.txt").read_text().split()) for k in ("train_val", "test")}

    rep = Report()
    rep.h1("Stage 2: origins of the deviations in NIH ChestX-ray14")
    labels_from_metadata(rep, df)
    official_split(rep, df, split, pd.read_csv(data / "BBox_List_2017.csv"))
    rep.save(args.out)


if __name__ == "__main__":
    main()
