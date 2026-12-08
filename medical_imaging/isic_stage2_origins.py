"""Stage 2: origins of the deviations found in ISIC 2020 (mechanisms I1, I2 and I4)."""

from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from imaging_common import INK_MIN_AREA, Report, load_isic_metadata, pct, wilson_interval

CORNER_SAMPLE_PER_SITE = 1000
N_FOLDS = 5
SEED = 42


def ink_and_malignancy(rep, md):
    rep.h2("I1: ink markings and malignancy")
    md = md[md["ink_share"].notna()].assign(ink=lambda d: d["ink_share"] > INK_MIN_AREA)
    rep.stat("Images with ink markings", pct(int(md["ink"].sum()), len(md)))
    rows = []
    for site, g in md.groupby("site"):
        inked, plain = g[g["ink"]], g[~g["ink"]]
        row = {"site": site, "images": len(g), "% with ink": round(100 * g["ink"].mean(), 1),
               "malignant with ink": f"{int(inked['malignant'].sum())} of {len(inked)}",
               "% malignant with ink": round(100 * inked["malignant"].mean(), 2) if len(inked) else np.nan,
               "% malignant without ink": round(100 * plain["malignant"].mean(), 2)}
        row["ratio"] = round(row["% malignant with ink"] / row["% malignant without ink"], 1) if plain["malignant"].any() else np.nan
        rows.append(row)
    rep.table(pd.DataFrame(rows), index=False)


def site_from_corners(rep, md, per_site):
    rep.h2("I2: contributing site predicted from image corners")
    columns = [c for c in md.columns if c.startswith("corner_")]
    data = md.groupby("attribution", group_keys=False)[md.columns.tolist()].apply(
        lambda g: g.sample(min(len(g), per_site), random_state=SEED)).dropna(subset=columns + ["patient_id"])
    X, groups = data[columns].to_numpy(), data["patient_id"].to_numpy()
    rep.text(f"One-vs-rest gradient-boosted classifiers on the mean and standard deviation of the pixel values in the "
             f"four image corners ({len(columns)} features), {N_FOLDS}-fold cross-validation grouped by patient, "
             f"up to {per_site:,} images per site ({len(data):,} images).")
    rows = []
    for site in sorted(data["site"].unique()):
        y = (data["site"] == site).to_numpy().astype(int)
        scores = []
        for train, test in GroupKFold(n_splits=N_FOLDS).split(X, y, groups):
            model = HistGradientBoostingClassifier(max_iter=100, max_depth=5, random_state=SEED).fit(X[train], y[train])
            if len(set(y[test])) == 2:
                scores.append(roc_auc_score(y[test], model.predict_proba(X[test])[:, 1]))
        rows.append({"site": site, "images": int(y.sum()), "mean AUC": round(np.mean(scores), 3),
                     "lowest fold": round(min(scores), 3), "highest fold": round(max(scores), 3)})
    rep.table(pd.DataFrame(rows), index=False)


def site_and_malignancy(rep, md):
    rep.h2("I4: malignancy prevalence by contributing site")
    table = md.groupby("site")["malignant"].agg(images="size", malignant="sum")
    bounds = [wilson_interval(m, n) for m, n in zip(table["malignant"], table["images"])]
    table["% malignant"] = (100 * table["malignant"] / table["images"]).round(2)
    table["95% CI low"], table["95% CI high"] = [round(100 * lo, 2) for lo, _ in bounds], [round(100 * hi, 2) for _, hi in bounds]
    rep.table(table.sort_values("% malignant"))
    pairs = list(combinations(table.index, 2))
    apart = [(a, b) for a, b in pairs if table.loc[a, "95% CI high"] < table.loc[b, "95% CI low"]
             or table.loc[b, "95% CI high"] < table.loc[a, "95% CI low"]]
    rep.stat("Pairs of sites with non-overlapping intervals", f"{len(apart)} of {len(pairs)}")
    rep.stat("Highest over lowest prevalence", f"{table['% malignant'].max() / table['% malignant'].min():.0f}x")
    rep.stat("Site x diagnosis", f"chi-squared p = {chi2_contingency(pd.crosstab(md['site'], md['diagnosis_1']))[1]:.2g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata", required=True, help="ISIC 2020 metadata CSV")
    ap.add_argument("--measures", required=True, help="isic_image_measures.csv from isic_prepare.py")
    ap.add_argument("--out", default="reports/isic_stage2_origins.md")
    ap.add_argument("--corner-sample", type=int, default=CORNER_SAMPLE_PER_SITE, help="images per site for I2")
    args = ap.parse_args()

    md = load_isic_metadata(args.metadata).merge(pd.read_csv(args.measures), on="isic_id", how="left")
    rep = Report()
    rep.h1("Stage 2: origins of the deviations in ISIC 2020")
    ink_and_malignancy(rep, md)
    site_from_corners(rep, md, args.corner_sample)
    site_and_malignancy(rep, md)
    rep.save(args.out)


if __name__ == "__main__":
    main()
