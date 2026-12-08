"""Stage 3: automated ICD coding from MIMIC-IV discharge summaries (coding intensity, diagnosis position)."""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, cross_val_predict

from text_common import Report, find_csv, load_cmr, normalise_code

SEED = 0
TEST_SHARE = 0.25
TFIDF = dict(ngram_range=(1, 2), min_df=5, max_features=50_000, sublinear_tf=True, strip_accents="unicode")

MIN_POSITIVES = 50
MIN_TRAIN_POSITIVES = 20
MIN_BIN_POSITIVES = 5
THRESHOLD_FOLDS = 3
ATTRIBUTES = {"codes": "ICD-10 codes of the admission", "age": "age (anchor_age)", "los_days": "length of stay (days)"}

VALIDATION_SHARE = 0.20
MIN_TRAIN_SUPPORT = 100
MAX_CODES = 150
POSITION_BINS = {"1": 1, "2": 2, "3": 3, "4-5": 5, "6-10": 10, "11-20": 20, "21+": np.inf}
LATE_POSITION = 5
MIN_INSTANCES = 5

DIAGNOSIS_HEADINGS = [
    r"(?:(?:principal|primary|final|discharge|admission|admitting|secondary) )?diagnos(?:is|es)",
    r"diagnos(?:is|es) (?:at|on) (?:admission|discharge)",
    r"(?:principal|primary|final|discharge|admission|admitting|secondary) dx",
    r"(?:primary|discharge|final) diagnostic impressions?",
    r"(?:discharge|final) diagnos(?:is|es) \d+",
]
OTHER_HEADINGS = {
    "name", "unit no", "admission date", "discharge date", "date of birth", "sex", "service", "attending",
    "allergies", "chief complaint", "major surgical or invasive procedure", "past medical history",
    "social history", "family history", "physical exam", "vitals", "physical examination", "discharge condition",
    "discharge disposition", "discharge medications", "medications on admission", "discharge instructions",
    "followup instructions", "follow up instructions", "follow up", "medications", "review of systems",
    "discharge status", "hospital events", "laboratory data", "discharge labs", "brief history",
    "condition on discharge", "reason for admission", "procedures", "procedures performed", "instructions",
    "code status", "hospital course", "brief hospital course", "history of present illness", "hpi", "assessment",
    "assessment and plan", "assessment plan", "pertinent results", "relevant results", "ed course", "icu course",
    "clinical course",
}
HEADING = re.compile(r"([A-Za-z][A-Za-z0-9 /&()'+,._-]{1,70}):\s*(.*?)\s*")


def load(note_dir, hosp_dir):
    """One text per admission (in file order) and the ICD-10 diagnoses."""
    notes = pd.read_csv(find_csv(note_dir, "discharge"), usecols=["subject_id", "hadm_id", "text"]).dropna()
    notes = notes.astype({"subject_id": "int64", "hadm_id": "int64"})
    notes = notes.groupby(["subject_id", "hadm_id"], sort=False)["text"].agg("\n\n".join).reset_index()
    dx = pd.read_csv(find_csv(hosp_dir, "diagnoses_icd"), dtype={"icd_code": str})
    dx = dx[dx["icd_version"] == 10].dropna(subset=["hadm_id", "icd_code"]).copy()
    dx["hadm_id"] = dx["hadm_id"].astype("int64")
    dx["code"] = dx["icd_code"].map(normalise_code)
    return notes, dx


def draw(notes, n):
    return (notes.sample(n, random_state=SEED) if n and n < len(notes) else notes).reset_index(drop=True)


def best_f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def classifier():
    return LogisticRegression(C=1.0, max_iter=1000, solver="liblinear")


def coding_intensity(rep, notes, dx, cmr, hosp_dir, sample, bins):
    """One classifier per Elixhauser measure; AUC by code count, age and length of stay."""
    rep.h2("Coding intensity")
    notes = draw(notes[notes["hadm_id"].isin(dx["hadm_id"])].sort_values(["subject_id", "hadm_id"]), sample)
    dx = dx[dx["hadm_id"].isin(notes["hadm_id"])]
    labels = {measure: notes["hadm_id"].isin(dx.loc[dx["code"].isin(codes), "hadm_id"]).to_numpy()
              for measure, codes in cmr.items()}

    admissions = pd.read_csv(find_csv(hosp_dir, "admissions"), usecols=["hadm_id", "admittime", "dischtime"],
                             parse_dates=["admittime", "dischtime"])
    admissions["los_days"] = (admissions["dischtime"] - admissions["admittime"]).dt.total_seconds() / 86400
    patients = pd.read_csv(find_csv(hosp_dir, "patients"), usecols=["subject_id", "anchor_age"])
    notes = notes.merge(admissions[["hadm_id", "los_days"]], on="hadm_id", how="left")
    notes = notes.merge(patients.rename(columns={"anchor_age": "age"}), on="subject_id", how="left")
    notes["codes"] = notes["hadm_id"].map(dx.groupby("hadm_id").size())

    train, test = next(GroupShuffleSplit(n_splits=1, test_size=TEST_SHARE, random_state=SEED)
                       .split(notes, groups=notes["subject_id"]))
    vectoriser = TfidfVectorizer(**TFIDF)
    x_train = vectoriser.fit_transform(notes["text"].iloc[train])
    x_test = vectoriser.transform(notes["text"].iloc[test])
    held_out = notes.iloc[test].reset_index(drop=True)
    truth, score, predicted = {}, {}, {}
    for measure, y in labels.items():
        if y.sum() < MIN_POSITIVES or y[train].sum() < MIN_TRAIN_POSITIVES or y[test].all() or not y[test].any():
            continue
        out_of_fold = cross_val_predict(classifier(), x_train, y[train], cv=THRESHOLD_FOLDS,
                                        method="predict_proba")[:, 1]
        truth[measure] = y[test]
        score[measure] = classifier().fit(x_train, y[train]).predict_proba(x_test)[:, 1]
        predicted[measure] = score[measure] >= best_f1_threshold(y[train], out_of_fold)
        print(f"{measure}: AUC {roc_auc_score(truth[measure], score[measure]):.3f}")

    rep.stat("Admissions", f"{len(train):,} for training, {len(test):,} held out "
                           f"({held_out['subject_id'].nunique():,} patients)")
    per_measure = pd.DataFrame([{"measure": m, "held-out positives": int(truth[m].sum()),
                                 "AUC": roc_auc_score(truth[m], score[m])} for m in truth])
    rep.stat("Comorbidity measures modelled", f"{len(truth)} of {len(cmr)}")
    rep.stat("Mean AUC over measures", f"{per_measure['AUC'].mean():.3f}")
    rep.table(per_measure.round(3))

    def mean_auc(rows):
        aucs = [roc_auc_score(truth[m][rows], score[m][rows]) for m in truth
                if MIN_BIN_POSITIVES <= truth[m][rows].sum() < rows.sum()]
        return np.mean(aucs) if aucs else np.nan, len(aucs)

    for attribute, label in ATTRIBUTES.items():
        values = held_out[attribute].astype(float)
        groups = pd.qcut(values, bins, duplicates="drop")
        rows = []
        for interval in groups.cat.categories:
            members = (groups == interval).to_numpy()
            auc, n_measures = mean_auc(members)
            rows.append({label: str(interval), "admissions": int(members.sum()), "median": values[members].median(),
                         "mean AUC": auc, "measures": n_measures})
        rep.text(f"AUC by {label} (quantile groups; mean over the measures with at least {MIN_BIN_POSITIVES} "
                 "positives and one negative in the group):")
        rep.table(pd.DataFrame(rows).round(3))

    for attribute in ("age", "los_days"):
        rho, p = spearmanr(held_out["codes"], held_out[attribute], nan_policy="omit")
        rep.stat(f"Spearman correlation of code count and {ATTRIBUTES[attribute]} (held-out admissions)",
                 f"{rho:.2f} (p = {p:.1e})")

    z = held_out[list(ATTRIBUTES)].astype(float)
    z = z.fillna(z.median())
    z = ((z - z.mean()) / z.std(ddof=0)).to_numpy()
    measures = sorted(truth)
    indicators = np.eye(len(measures))[:, 1:]
    design = np.vstack([np.hstack([z, np.tile(indicators[i], (len(z), 1))]) for i in range(len(measures))])
    y_true = np.concatenate([truth[m] for m in measures])
    wrong = np.concatenate([predicted[m] != truth[m] for m in measures])
    table = pd.DataFrame({"attribute (per standard deviation)": list(ATTRIBUTES.values())})
    for error, rows in (("false positive", ~y_true), ("false negative", y_true)):
        model = LogisticRegression(C=1.0, max_iter=2000).fit(design[rows], wrong[rows])
        table[f"{error}: log-odds"] = model.coef_[0][:len(ATTRIBUTES)]
        table[f"{error}: odds ratio"] = np.exp(model.coef_[0][:len(ATTRIBUTES)])
    rep.text("Joint logistic regression of the errors on the three attributes, with an indicator per measure. "
             f"Predictions use the threshold with the best F1 in {THRESHOLD_FOLDS}-fold cross-validation on the "
             "training admissions.")
    rep.table(table.round(3))


def heading(line):
    """'diagnosis', 'known' or 'other' if the line is a section heading, else None."""
    line = line.strip()
    match = HEADING.fullmatch(line)
    name = re.sub(r"[^a-z0-9]+", " ", (match.group(1) if match else line).lower()).strip()
    if not name or len(name.split()) > 10:
        return None
    if any(re.fullmatch(pattern, name) for pattern in DIAGNOSIS_HEADINGS):
        return "diagnosis"
    if name in OTHER_HEADINGS:
        return "known"
    if match and not match.group(2) and len(name.split()) <= 8:
        return "other"
    return None


def strip_diagnosis_sections(text):
    """Remove the sections titled as diagnosis lists; a list ends at the next known heading."""
    kept, in_diagnosis = [], False
    for line in text.splitlines(keepends=True):
        kind = heading(line)
        if kind == "diagnosis":
            in_diagnosis = True
        elif kind == "known" or (kind == "other" and not in_diagnosis):
            in_diagnosis = False
        if not in_diagnosis:
            kept.append(line)
    return "".join(kept)


def within_code_slope(rows, outcome):
    """Change per doubling of the position within code, adjusted for code count and note length (OLS with code
    fixed effects, patient-clustered standard error)."""
    x = np.log2(rows[["seq_num", "n_codes", "note_len"]].to_numpy(dtype=float))
    y = rows[outcome].to_numpy(dtype=float, copy=True)
    code, codes = pd.factorize(rows["code"])
    size = np.bincount(code)
    x -= np.stack([np.bincount(code, weights=x[:, j]) / size for j in range(x.shape[1])], axis=1)[code]
    y -= (np.bincount(code, weights=y) / size)[code]
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    patient, patients = pd.factorize(rows["subject_id"])
    scores = np.zeros((len(patients), x.shape[1]))
    np.add.at(scores, patient, x * (y - x @ beta)[:, None])
    bread = np.linalg.pinv(x.T @ x)
    g, n, k = len(patients), len(rows), x.shape[1] + len(codes)
    se = np.sqrt((g / (g - 1)) * ((n - 1) / (n - k)) * (bread @ scores.T @ scores @ bread)[0, 0])
    return beta[0], beta[0] - norm.ppf(0.975) * se, beta[0] + norm.ppf(0.975) * se, 2 * norm.sf(abs(beta[0] / se))


def diagnosis_position(rep, notes, dx, sample, n_boot):
    """One classifier per ICD-10 code; recall of the coded diagnoses by their position in the code list."""
    rep.h2("Diagnosis position")
    dx = dx[dx["code"].str.fullmatch(r"[A-Z][0-9][A-Z0-9]+") & (dx["seq_num"] >= 1)]
    dx = dx.sort_values("seq_num", kind="stable").drop_duplicates(["hadm_id", "code"])
    notes = draw(notes[notes["hadm_id"].isin(dx["hadm_id"])], sample)
    dx = dx[dx["hadm_id"].isin(notes["hadm_id"])]
    stripped = notes["text"].map(strip_diagnosis_sections)
    rep.stat("Notes with a diagnosis section removed", f"{int((stripped != notes['text']).sum()):,} of {len(notes):,}")
    notes["text"] = stripped
    notes["note_len"] = notes["text"].str.len().clip(lower=1)
    notes["n_codes"] = notes["hadm_id"].map(dx.groupby("hadm_id")["code"].nunique())

    rest, test = next(GroupShuffleSplit(n_splits=1, test_size=TEST_SHARE, random_state=SEED)
                      .split(notes, groups=notes["subject_id"]))
    fit, validation = next(GroupShuffleSplit(n_splits=1, test_size=VALIDATION_SHARE, random_state=SEED + 1)
                           .split(rest, groups=notes["subject_id"].iloc[rest]))
    train, validation = rest[fit], rest[validation]
    hadm = notes["hadm_id"].to_numpy()
    support = dx[dx["hadm_id"].isin(hadm[train])].groupby("code")["hadm_id"].nunique()
    support = support[support >= MIN_TRAIN_SUPPORT].sort_values(ascending=False, kind="stable").head(MAX_CODES)
    rep.stat("Admissions", f"{len(train):,} training, {len(validation):,} validation, {len(test):,} held out")
    rep.stat("ICD-10 codes modelled", f"{len(support):,} ({support.min():,} to {support.max():,} training admissions)")

    vectoriser = TfidfVectorizer(**TFIDF)
    x_train = vectoriser.fit_transform(notes["text"].iloc[train])
    x_validation, x_test = (vectoriser.transform(notes["text"].iloc[rows]) for rows in (validation, test))
    held_out = notes.iloc[test].reset_index(drop=True)
    position = pd.Series(np.arange(len(test)), index=hadm[test])
    parts = []
    for i, code in enumerate(support.index, 1):
        coded = dx.loc[dx["code"] == code, ["hadm_id", "seq_num"]]
        y = np.isin(hadm, coded["hadm_id"])
        model = classifier().fit(x_train, y[train])
        validated = MIN_INSTANCES <= y[validation].sum() < len(validation)
        threshold = best_f1_threshold(y[validation], model.predict_proba(x_validation)[:, 1]) if validated else 0.5
        positives = coded[coded["hadm_id"].isin(position.index)].copy()
        positives["p"] = model.predict_proba(x_test)[position[positives["hadm_id"]].to_numpy(), 1]
        positives["hit"] = (positives["p"] >= threshold).astype(int)
        parts.append(positives.assign(code=code))
        if i % 25 == 0:
            print(f"{i}/{len(support)} codes")
    coded = pd.concat(parts).merge(held_out[["hadm_id", "subject_id", "n_codes", "note_len"]], on="hadm_id")
    coded["position"] = pd.cut(coded["seq_num"], [0] + list(POSITION_BINS.values()), labels=list(POSITION_BINS))

    patient, patients = np.unique(coded["subject_id"], return_inverse=True)[::-1]
    group = coded["position"].cat.codes.to_numpy()
    n, hits = np.zeros((len(patients), len(POSITION_BINS))), np.zeros((len(patients), len(POSITION_BINS)))
    np.add.at(n, (patient, group), 1)
    np.add.at(hits, (patient, group), coded["hit"].to_numpy())
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(patients), np.full(len(patients), 1 / len(patients)), size=n_boot)
    with np.errstate(invalid="ignore"):
        resampled = (weights @ hits) / (weights @ n)
    rows = []
    for i, label in enumerate(POSITION_BINS):
        members = coded[coded["position"] == label]
        by_code = members.groupby("code")["hit"].agg(["size", "mean"])
        draws = resampled[:, i][~np.isnan(resampled[:, i])]
        low, high = np.percentile(draws, [2.5, 97.5]) if len(draws) else (np.nan, np.nan)
        rows.append({"position": label, "coded diagnoses": len(members), "codes": members["code"].nunique(),
                     "recall": members["hit"].mean(), "95% CI low": low, "95% CI high": high,
                     f"mean recall over codes (at least {MIN_INSTANCES} instances)":
                         by_code.loc[by_code["size"] >= MIN_INSTANCES, "mean"].mean(),
                     "mean predicted probability": members["p"].mean()})
    rep.text("Recall of the coded diagnoses among held-out admissions by position in the code list (seq_num); "
             f"intervals from {n_boot:,} bootstrap resamples of patients:")
    rep.table(pd.DataFrame(rows).round(3))

    primary, late = coded[coded["seq_num"] == 1], coded[coded["seq_num"] >= LATE_POSITION]
    both = pd.DataFrame({"n primary": primary.groupby("code").size(), "n late": late.groupby("code").size(),
                         "recall primary": primary.groupby("code")["hit"].mean(),
                         "recall late": late.groupby("code")["hit"].mean()}).dropna()
    both = both[(both["n primary"] >= MIN_INSTANCES) & (both["n late"] >= MIN_INSTANCES)]
    difference = both["recall late"] - both["recall primary"]
    rep.text(f"Same code as primary diagnosis and at position {LATE_POSITION} or later (codes with at least "
             f"{MIN_INSTANCES} held-out instances of each):")
    rep.stat("Codes compared", len(both))
    if len(both):
        rep.stat("Mean difference in recall (late minus primary)", f"{100 * difference.mean():.1f} percentage points")
        rep.stat("Median difference", f"{100 * difference.median():.1f} percentage points")
        rep.stat("Codes with lower recall when late", f"{int((difference < 0).sum())} of {len(both)}")
        if (difference != 0).any():
            rep.stat("Wilcoxon signed-rank p", f"{wilcoxon(difference).pvalue:.2e}")

    rows = []
    for outcome, label in (("hit", "recall"), ("p", "predicted probability")):
        effect, lo, hi, p = within_code_slope(coded, outcome)
        rows.append({"outcome": label, "change per doubling of the position": effect, "95% CI low": lo,
                     "95% CI high": hi, "p": f"{p:.1e}"})
    rep.text("Within-code association with the position, adjusted for the code count and the note length "
             "(linear model with code fixed effects, standard errors clustered by patient):")
    rep.table(pd.DataFrame(rows).round(4))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--note-dir", required=True, help="MIMIC-IV-Note note/ directory")
    ap.add_argument("--hosp-dir", required=True, help="MIMIC-IV hosp/ directory")
    ap.add_argument("--cmr", required=True, help="AHRQ Elixhauser CMR reference workbook (CMR-Reference-File-*.xlsx)")
    ap.add_argument("--sample", type=int, default=20_000, help="admissions drawn at random (0 = all)")
    ap.add_argument("--bins", type=int, default=10, help="quantile groups for the coding-intensity tables")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="reports/mimic_note_stage3_icd_coding.md")
    args = ap.parse_args()

    notes, dx = load(args.note_dir, args.hosp_dir)
    rep = Report()
    rep.h1("MIMIC-IV-Note: Stage 3 automated ICD coding")
    rep.text(f"TF-IDF (unigrams and bigrams) with one logistic regression per label; {TEST_SHARE:.0%} of the patients "
             f"held out; sample of {args.sample:,} admissions (0 = all), seed {SEED}.")
    coding_intensity(rep, notes, dx, load_cmr(args.cmr), args.hosp_dir, args.sample, args.bins)
    diagnosis_position(rep, notes, dx, args.sample, args.n_boot)
    rep.save(args.out)


if __name__ == "__main__":
    main()
