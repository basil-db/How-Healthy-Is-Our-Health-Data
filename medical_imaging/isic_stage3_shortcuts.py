"""Stage 3: predicted malignancy against ink, confirmation method and site at fixed diagnosis (ISIC 2020)."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

from imaging_common import INK_MIN_AREA, Report, load_isic_metadata

TEST_SHARE = 0.2
MIN_GROUP = 5
N_BOOT = 1000


def split(md, features, index, required, seed):
    """Patient-level split of the images that have features and the required metadata."""
    md = md[md["isic_id"].isin(index)].dropna(subset=["patient_id"] + required)
    patients = np.array(sorted(md["patient_id"].unique()))
    np.random.default_rng(seed).shuffle(patients)
    held_out = set(patients[:int(len(patients) * TEST_SHARE)])
    test = md["patient_id"].isin(held_out)
    rows = md["isic_id"].map(index).to_numpy()
    return (features[rows[~test.to_numpy()]], md[~test].reset_index(drop=True),
            features[rows[test.to_numpy()]], md[test].reset_index(drop=True))


def probe(X, y, seed):
    return LogisticRegression(max_iter=1000, solver="liblinear", C=1.0, class_weight="balanced", random_state=seed).fit(X, y)


def scored_test_set(md, features, index, required, seed):
    """Held-out images with the malignancy score of a probe trained on the other patients."""
    X_train, train, X_test, test = split(md, features, index, required, seed)
    model = probe(X_train, train["malignant"].to_numpy().astype(int), seed)
    return test.assign(score=model.predict_proba(X_test)[:, 1])


def patient_bootstrap(frame, statistic, seed, n_boot=N_BOOT):
    """Point estimate and 95% percentile interval, resampling patients with replacement."""
    rng = np.random.default_rng(seed)
    rows = frame.groupby("patient_id", sort=True).indices
    patients = list(rows)
    draws = []
    for _ in range(n_boot):
        sample = np.concatenate([rows[patients[i]] for i in rng.integers(0, len(patients), len(patients))])
        draws.append(statistic(frame.iloc[sample]))
    draws = np.asarray(draws, dtype=float)
    return statistic(frame), np.nanquantile(draws, 0.025), np.nanquantile(draws, 0.975)


def mean_scores(test, by, seed):
    rows = []
    for key, g in test.groupby(by):
        if len(g) < MIN_GROUP:
            continue
        mean, lo, hi = patient_bootstrap(g, lambda f: f["score"].mean(), seed)
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip([by] if isinstance(by, str) else by, key)), "images": len(g),
                     "patients": g["patient_id"].nunique(), "mean score": round(mean, 4), "95% CI": f"[{lo:.3f}, {hi:.3f}]"})
    return pd.DataFrame(rows)


def ink(rep, md, features, index, seed):
    rep.h2("Ink markings")
    test = scored_test_set(md, features, index, ["ink_share"], seed)
    test["ink"] = np.where(test["ink_share"] > INK_MIN_AREA, "with ink", "without ink")
    rep.text("Mean predicted malignancy of held-out images by diagnosis and ink marking:")
    rep.table(mean_scores(test[test["diagnosis_1"].isin(["Benign", "Malignant"])], ["diagnosis_1", "ink"], seed), index=False)


def confirmation(rep, md, features, index, seed):
    rep.h2("Confirmation method")
    test = scored_test_set(md, features, index, ["diagnosis_confirm_type"], seed)
    rep.text("Mean predicted malignancy of held-out benign images by confirmation method:")
    rep.table(mean_scores(test[test["diagnosis_1"] == "Benign"], "diagnosis_confirm_type", seed).sort_values(
        "mean score", ascending=False), index=False)


def site(rep, md, features, index, seed):
    rep.h2("Contributing site")
    X_train, train, X_test, test = split(md, features, index, ["attribution"], seed)
    y_train = train["malignant"].to_numpy().astype(int)

    predicted = LogisticRegression(max_iter=2000, C=1.0, random_state=seed).fit(X_train, train["site"]).predict(X_test)
    sites = sorted(set(train["site"]) | set(test["site"]))
    rep.stat("Accuracy of predicting the site from the image features",
             f"{accuracy_score(test['site'], predicted):.3f} (largest site: {test['site'].value_counts(normalize=True).iloc[0]:.3f})")
    rep.table(pd.DataFrame(confusion_matrix(test["site"], predicted, labels=sites), index=pd.Index(sites, name="true \\ predicted"),
                           columns=sites))

    centres = {s: X_train[(train["site"] == s).to_numpy()].mean(axis=0) for s in sites if (train["site"] == s).any()}
    overall = X_train.mean(axis=0)

    def centred(X, frame):
        return X - np.stack([centres.get(s, overall) for s in frame["site"]])

    test = test.assign(score=probe(X_train, y_train, seed).predict_proba(X_test)[:, 1],
                       centred_score=probe(centred(X_train, train), y_train, seed).predict_proba(centred(X_test, test))[:, 1])

    def auc(frame, column):
        return roc_auc_score(frame["malignant"], frame[column]) if frame["malignant"].nunique() == 2 else np.nan

    drop, lo, hi = patient_bootstrap(test, lambda f: auc(f, "score") - auc(f, "centred_score"), seed)
    rep.stat("AUC of the malignancy probe", f"{auc(test, 'score'):.3f}")
    rep.stat("AUC after subtracting each site's training mean from the features", f"{auc(test, 'centred_score'):.3f}")
    rep.stat("Difference", f"{drop:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    benign = mean_scores(test[~test["malignant"]], "site", seed)
    benign["site % malignant"] = benign["site"].map(100 * md.groupby("site")["malignant"].mean()).round(2)
    rep.text("Mean predicted malignancy of held-out benign images by site:")
    rep.table(benign.sort_values("mean score"), index=False)
    rep.stat("Highest over lowest mean score", f"{benign['mean score'].max() / benign['mean score'].min():.1f}x")
    rho, p = spearmanr(benign["site % malignant"], benign["mean score"])
    rep.stat("Site prevalence vs mean score", f"Spearman rho = {rho:+.2f} (p = {p:.2g}, {len(benign)} sites)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata", required=True, help="ISIC 2020 metadata CSV")
    ap.add_argument("--measures", required=True, help="isic_image_measures.csv from isic_prepare.py")
    ap.add_argument("--features", required=True, help="isic_resnet18.npz from isic_prepare.py")
    ap.add_argument("--out", default="reports/isic_stage3_shortcuts.md")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    md = load_isic_metadata(args.metadata).merge(pd.read_csv(args.measures)[["isic_id", "ink_share"]], on="isic_id", how="left")
    cached = np.load(args.features, allow_pickle=True)
    features = cached["features"].astype(np.float32)
    index = {isic_id: i for i, isic_id in enumerate(cached["isic_ids"])}

    rep = Report()
    rep.h1("Stage 3: shortcut tests on ISIC 2020")
    rep.text(f"A logistic regression on ResNet-18 features is trained on {100 * (1 - TEST_SHARE):.0f}% of the patients and "
             f"scores the images of the others. Intervals: 95% percentile bootstrap over patients, {N_BOOT:,} resamples.")
    ink(rep, md, features, index, args.seed)
    confirmation(rep, md, features, index, args.seed)
    site(rep, md, features, index, args.seed)
    rep.save(args.out)


if __name__ == "__main__":
    main()
