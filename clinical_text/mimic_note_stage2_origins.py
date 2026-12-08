"""Stage 2: origin analysis for MIMIC-IV-Note (T1 codes and documentation, T3 duplicate reports, T4 missing
admission IDs)."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from text_common import Report, connect, load_cmr, normalise_code, pct, scalar, sql, text_groups

SEED = 0
TOP_CODES = 50
N_FOLDS = 5
MIN_FOLD_POSITIVES = 5
TFIDF = dict(ngram_range=(1, 2), min_df=5, max_features=50_000, sublinear_tf=True, strip_accents="unicode")
MIN_PATIENTS = 30
TOP_EXAMS = 15


def codes_and_notes(rep, con, sample):
    """T1: confident learning on the most frequent ICD-10 codes (Northcutt et al. 2021, one code at a time)."""
    rep.h2("T1: diagnosis codes and the discharge summary")
    notes = sql(con, """
        SELECT subject_id, hadm_id, string_agg(text, chr(10) || chr(10) ORDER BY note_id) AS text
        FROM discharge WHERE hadm_id IS NOT NULL AND text IS NOT NULL GROUP BY 1, 2 ORDER BY 1, 2""")
    dx = sql(con, "SELECT hadm_id, trim(icd_code) AS code FROM diagnoses_icd "
                  "WHERE icd_version = 10 AND hadm_id IS NOT NULL AND icd_code IS NOT NULL")
    dx = dx[dx["hadm_id"].isin(notes["hadm_id"])]
    codes = list(dx["code"].value_counts().head(TOP_CODES).index)
    labels = np.column_stack([notes["hadm_id"].isin(dx.loc[dx["code"] == code, "hadm_id"]) for code in codes])
    keep = np.flatnonzero(labels.any(axis=1))
    if sample and sample < len(keep):
        keep = keep[np.random.default_rng(SEED).choice(len(keep), sample, replace=False)]
    texts, labels = notes["text"].to_numpy()[keep], labels[keep]

    probability = np.zeros(labels.shape, dtype=np.float32)
    folds = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(texts)
    for fold, (train, test) in enumerate(folds, 1):
        print(f"fold {fold}/{N_FOLDS}")
        vectoriser = TfidfVectorizer(**TFIDF)
        x_train, x_test = vectoriser.fit_transform(texts[train]), vectoriser.transform(texts[test])
        for j in range(len(codes)):
            y = labels[train, j]
            if y.sum() < MIN_FOLD_POSITIVES or y.all():
                probability[test, j] = y.mean()
                continue
            model = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear").fit(x_train, y)
            probability[test, j] = model.predict_proba(x_test)[:, 1]

    rows = []
    for j, code in enumerate(codes):
        y, p = labels[:, j], probability[:, j]
        present = p >= p[y].mean()
        absent = (1 - p) >= (1 - p[~y]).mean()
        rows.append({"code": code, "coded": int(y.sum()), "coded, note confidently against": int((y & absent).sum()),
                     "not coded, note confidently for": int((~y & present).sum()), "AUC": roc_auc_score(y, p)})
    table = pd.DataFrame(rows)
    rep.text(f"One classifier per code (TF-IDF, logistic regression) on the {TOP_CODES} most frequent ICD-10 codes, "
             f"with out-of-fold probabilities from {N_FOLDS}-fold cross-validation. The note counts as confidently "
             "for a code when the probability reaches the mean probability of the admissions that carry the code, "
             "and as confidently against it when one minus the probability reaches the corresponding mean of the "
             "admissions without the code. Disagreements are candidates, not verified coding errors.")
    rep.stat("Admissions with at least one of the codes", f"{len(texts):,}")
    rep.stat("Coded, note confidently against", pct(int(table.iloc[:, 2].sum()), int(table["coded"].sum())))
    rep.stat("Not coded, note confidently for", f"{int(table.iloc[:, 3].sum()):,}")
    rep.stat("Mean AUC over codes", f"{table['AUC'].mean():.3f}")
    rep.table(table.round(3))


def conditions_across_admissions(rep, con, cmr):
    """T1: how often a comorbidity is coded again at the later admissions of the same patient."""
    rep.h2("T1: comorbidities across admissions of the same patient")
    dx = sql(con, "SELECT hadm_id, icd_code FROM diagnoses_icd "
                  "WHERE icd_version = 10 AND hadm_id IS NOT NULL AND icd_code IS NOT NULL")
    dx["code"] = dx["icd_code"].map(normalise_code)
    admissions = sql(con, "SELECT subject_id, hadm_id, admittime FROM admissions WHERE admittime IS NOT NULL")
    admissions = admissions[admissions["hadm_id"].isin(dx["hadm_id"])].sort_values(["subject_id", "admittime"])
    admissions["order"] = admissions.groupby("subject_id").cumcount()

    rows = []
    for measure, codes in cmr.items():
        coded = admissions["hadm_id"].isin(dx.loc[dx["code"].isin(codes), "hadm_id"])
        first = admissions[coded].groupby("subject_id")["order"].min()
        later = admissions["order"] > admissions["subject_id"].map(first)
        patients = admissions.loc[later, "subject_id"].nunique()
        if patients >= MIN_PATIENTS:
            rows.append({"measure": measure, "patients": patients, "later admissions": int(later.sum()),
                         "not coded %": 100 * (1 - coded[later].mean())})
    table = pd.DataFrame(rows, columns=["measure", "patients", "later admissions", "not coded %"])
    rep.text("For every patient with an Elixhauser comorbidity measure coded at some admission: the share of the "
             "later admissions (by admission time, admissions with ICD-10 codes only) at which no code of the "
             f"measure is recorded. Measures with at least {MIN_PATIENTS} such patients.")
    if len(table):
        quartiles = table["not coded %"].quantile([0.25, 0.5, 0.75])
        rep.stat("Not coded at a later admission, median over measures",
                 f"{quartiles[0.5]:.1f}% (interquartile range {quartiles[0.25]:.1f} to {quartiles[0.75]:.1f})")
    rep.table(table.sort_values("not coded %", ascending=False).round(1))


def duplicate_reports(rep, con):
    """T3: radiology reports whose text is shared between patients."""
    rep.h2("T3: radiology reports shared between patients")
    text_groups(con, "radiology")
    shared = "radiology_text WHERE patients > 1"
    n_shared = scalar(con, f"SELECT COUNT(*) FROM {shared}")
    rep.stat("Reports with the same text as a report of another patient",
             pct(n_shared, scalar(con, "SELECT COUNT(*) FROM radiology")))
    rep.stat("Groups of such reports", f"{scalar(con, f'SELECT COUNT(DISTINCT h) FROM {shared}'):,}")
    rep.stat("Of these reports, with a de-identification placeholder (`___`)",
             pct(scalar(con, f"SELECT COUNT(*) FROM {shared} AND note_id IN "
                             "(SELECT note_id FROM radiology WHERE contains(text, '___'))"), n_shared))

    exams = sql(con, f"""
        SELECT field_value AS exam, COUNT(DISTINCT d.note_id) AS reports,
               COUNT(DISTINCT d.note_id) FILTER (WHERE t.patients > 1) AS "shared between patients"
        FROM radiology_detail d JOIN radiology_text t USING (note_id)
        WHERE field_name = 'exam_name'
        GROUP BY 1 ORDER BY 3 DESC, 2 DESC, 1 LIMIT {TOP_EXAMS}""")
    exams["shared %"] = (100 * exams["shared between patients"] / exams["reports"]).round(2)
    rep.text(f"The {TOP_EXAMS} examinations with the most shared reports (exam_name in radiology_detail):")
    rep.table(exams)


def missing_admission_ids(rep, con):
    """T4: notes without hadm_id, and what changes when they are set aside."""
    rep.h2("T4: notes without an admission ID")
    by_type = sql(con, "SELECT note_type, COUNT(*) AS notes, COUNT(*) - COUNT(hadm_id) AS \"without hadm_id\" "
                       "FROM radiology GROUP BY 1 ORDER BY 2 DESC")
    by_type["without hadm_id %"] = (100 * by_type["without hadm_id"] / by_type["notes"]).round(1)
    rep.table(by_type)
    rep.stat("Radiology reports without hadm_id",
             pct(int(by_type["without hadm_id"].sum()), int(by_type["notes"].sum())))

    scopes = {"all reports": "TRUE", "with hadm_id": "hadm_id IS NOT NULL", "without hadm_id": "hadm_id IS NULL"}
    rows = []
    for scope, where in scopes.items():
        keys = con.execute(f"""
            SELECT COUNT(*), COUNT(*) FILTER (WHERE n > 1), COALESCE(SUM(n) FILTER (WHERE n > 1), 0)
            FROM (SELECT COUNT(*) AS n FROM radiology WHERE {where}
                  GROUP BY subject_id, hadm_id, note_seq)""").fetchone()
        order = scalar(con, f"""
            SELECT COUNT(*) FROM (SELECT note_seq < LAG(note_seq) OVER (PARTITION BY subject_id, hadm_id
                                  ORDER BY charttime) AS lower FROM radiology WHERE {where}) WHERE lower""")
        rows.append({"reports": scope, "(subject_id, hadm_id, note_seq) keys": keys[0],
                     "keys with several reports": keys[1], "reports on such keys": int(keys[2]),
                     "note_seq lower than in the preceding report (by charttime)": order})
    rep.text("Key uniqueness and note_seq order within (subject_id, hadm_id):")
    rep.table(pd.DataFrame(rows))
    rep.stat("Note types on keys with several reports", ", ".join(sql(con, """
        SELECT types || ' (' || COUNT(*) || ')' AS label
        FROM (SELECT STRING_AGG(DISTINCT note_type, '+' ORDER BY note_type) AS types FROM radiology
              GROUP BY subject_id, hadm_id, note_seq HAVING COUNT(*) > 1)
        GROUP BY types ORDER BY COUNT(*) DESC""")["label"]) or "none")

    files = {name: f"SELECT subject_id, note_seq FROM {name}" for name in ("discharge", "radiology")}
    files["both files"] = " UNION ALL ".join(files.values())
    rows = []
    for name, query in files.items():
        row = con.execute(f"""
            SELECT COUNT(*), COUNT(*) FILTER (WHERE lowest = 1), COUNT(*) FILTER (WHERE span > used)
            FROM (SELECT MIN(note_seq) AS lowest, MAX(note_seq) - MIN(note_seq) + 1 AS span,
                         COUNT(DISTINCT note_seq) AS used FROM ({query}) GROUP BY subject_id)""").fetchone()
        rows.append({"notes": name, "patients": row[0], "note_seq starts at 1": row[1], "gaps in note_seq": row[2]})
    rep.text("note_seq per patient:")
    rep.table(pd.DataFrame(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--note-dir", required=True, help="MIMIC-IV-Note note/ directory")
    ap.add_argument("--hosp-dir", required=True, help="MIMIC-IV hosp/ directory")
    ap.add_argument("--db", default=None, help="DuckDB file (default: <note-dir>/mimic_note.duckdb)")
    ap.add_argument("--cmr", required=True, help="AHRQ Elixhauser CMR reference workbook (CMR-Reference-File-*.xlsx)")
    ap.add_argument("--sample", type=int, default=0, help="admissions drawn at random for T1 (0 = all)")
    ap.add_argument("--out", default="reports/mimic_note_stage2_origins.md")
    args = ap.parse_args()

    con = connect(args.note_dir, args.hosp_dir, args.db)
    rep = Report()
    rep.h1("MIMIC-IV-Note: Stage 2 origin analysis")
    codes_and_notes(rep, con, args.sample)
    conditions_across_admissions(rep, con, load_cmr(args.cmr))
    duplicate_reports(rep, con)
    missing_admission_ids(rep, con)
    rep.save(args.out)


if __name__ == "__main__":
    main()
