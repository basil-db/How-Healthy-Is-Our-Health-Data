"""Stage 3: in-hospital mortality prediction in eICU-CRD and its dependence on measurement patterns."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from eicu_common import DAY, DIED, Report, connect, num, pct, sql

LABS = ["sodium", "potassium", "chloride", "bicarbonate", "bun", "creatinine", "glucose", "lactate",
        "wbc x 1000", "platelets x 1000", "ph", "pao2"]
SELECTIVE_LABS = ["lactate", "ph", "pao2"]
ETHNICITIES = ["Caucasian", "African American", "Hispanic", "Asian"]
ADMIT_SOURCES = ["Emergency Department", "Operating Room", "Floor"]
UNIT_TYPES = ["Med-Surg ICU", "MICU", "Cardiac ICU", "SICU"]
TEMPERATURE_RANGE = (25, 45)
BMI_RANGE = (10, 80)

MIN_LOS = 240
MIN_VITAL_ROWS = 12
N_FOLDS = 5
SEED = 42
XGB_PARAMS = dict(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=10, eval_metric="logloss", random_state=SEED, verbosity=0, n_jobs=-1)

SPO2_CEILING_SHARE = 0.5
SPO2_MIN_READINGS = 20
HR_MAX_DISTINCT = 5
HR_MIN_READINGS = 50
MIN_GROUP_SIZE = 50
N_BOOT = 1000
CHUNK = 20000


def in_chunks(con, query, stays):
    stays = [int(s) for s in stays]
    frames = [sql(con, query.format(ids=",".join(map(str, stays[i:i + CHUNK])))) for i in range(0, len(stays), CHUNK)]
    return pd.concat(frames, ignore_index=True)


def slug(name):
    return name.lower().replace(" ", "_").replace("-", "_")


def build_cohort(con, min_los):
    """First ICU stay per patient with at least `min_los` minutes, laboratory and vital-sign data."""
    patient = sql(con, f"""
        SELECT p.*, {num('unitdischargeoffset')} AS los_min, CAST({DIED} AS INTEGER) AS died
        FROM patient p
        WHERE {num('unitdischargeoffset')} >= {min_los}
          AND patientunitstayid IN (SELECT patientunitstayid FROM lab)
          AND patientunitstayid IN (SELECT patientunitstayid FROM vitalPeriodic WHERE observationoffset IS NOT NULL
                                    GROUP BY patientunitstayid HAVING COUNT(*) >= {MIN_VITAL_ROWS})""")
    first = patient.groupby("uniquepid")["patientunitstayid"].min()
    cohort = patient[patient["patientunitstayid"].isin(first)].sort_values("uniquepid", kind="stable")
    return cohort.set_index("patientunitstayid")


def demographics(cohort):
    age = pd.to_numeric(cohort["age"], errors="coerce").mask(cohort["age"].astype(str).str.startswith(">"), 89.0)
    height = pd.to_numeric(cohort["admissionheight"], errors="coerce") / 100
    bmi = (pd.to_numeric(cohort["admissionweight"], errors="coerce") / height ** 2).clip(*BMI_RANGE)
    out = pd.DataFrame({"age": age.fillna(age.median()), "is_male": (cohort["gender"] == "Male").astype(int),
                        "bmi": bmi.fillna(bmi.median())})
    for prefix, column, values in [("eth", "ethnicity", ETHNICITIES), ("src", "unitadmitsource", ADMIT_SOURCES),
                                   ("unit", "unittype", UNIT_TYPES)]:
        for value in values:
            out[f"{prefix}_{slug(value)}"] = (cohort[column] == value).astype(int)
    return out


def vital_features(con, stays, window):
    lo, hi = TEMPERATURE_RANGE
    return in_chunks(con, f"""
        WITH v AS (
            SELECT v.patientunitstayid, {num('v.heartrate')} AS hr, {num('v.sao2')} AS spo2,
                   {num('v.respiration')} AS rr, {num('v.systemicmean')} AS map,
                   CASE WHEN {num('v.temperature')} BETWEEN {lo} AND {hi} THEN {num('v.temperature')} END AS temp
            FROM vitalPeriodic v JOIN patient p USING (patientunitstayid)
            WHERE v.patientunitstayid IN ({{ids}})
              AND v.observationoffset BETWEEN 0 AND LEAST({window}, p.unitdischargeoffset))
        SELECT patientunitstayid,
               AVG(hr) AS hr_mean, MIN(hr) AS hr_min, MAX(hr) AS hr_max, STDDEV(hr) AS hr_std,
               AVG(spo2) AS spo2_mean, MIN(spo2) AS spo2_min, STDDEV(spo2) AS spo2_std,
               AVG(rr) AS rr_mean, MAX(rr) AS rr_max, AVG(map) AS map_mean, MIN(map) AS map_min,
               AVG(temp) AS temp_mean, MAX(temp) AS temp_max,
               CAST(COUNT(map) > 0 AS INTEGER) AS has_invasive_bp,
               CAST(COUNT(temp) > 0 AS INTEGER) AS has_temperature,
               COUNT(*) AS n_vital_readings
        FROM v GROUP BY patientunitstayid""", stays).set_index("patientunitstayid")


def lab_rows(con, stays, window):
    """Per stay and laboratory test within the window: number of results and time of the first."""
    return in_chunks(con, f"""
        SELECT l.patientunitstayid, LOWER(CAST(l.labname AS VARCHAR)) AS lab,
               COUNT(*) AS n_rows, MIN(l.labresultoffset) AS first_offset,
               COUNT({num('l.labresult')}) AS val_count, AVG({num('l.labresult')}) AS val_mean,
               MIN({num('l.labresult')}) AS val_min, MAX({num('l.labresult')}) AS val_max
        FROM lab l JOIN patient p USING (patientunitstayid)
        WHERE l.patientunitstayid IN ({{ids}})
          AND l.labresultoffset BETWEEN 0 AND LEAST({window}, p.unitdischargeoffset)
        GROUP BY l.patientunitstayid, LOWER(CAST(l.labname AS VARCHAR))""", stays)


def lab_features(labs):
    """Mean, minimum, maximum and number of numeric results of every laboratory test in `LABS`."""
    labs = labs[labs["lab"].isin(LABS) & (labs["val_count"] > 0)]
    wide = labs.pivot(index="patientunitstayid", columns="lab", values=["val_count", "val_max", "val_mean", "val_min"])
    wide.columns = [f"lab_{lab}_{stat.replace('val_', '')}" for stat, lab in wide.columns]
    for lab in SELECTIVE_LABS:
        wide[f"has_{lab}"] = (wide.get(f"lab_{lab}_count", pd.Series(0, index=wide.index)).fillna(0) > 0).astype(int)
    return wide


def apache_features(con, stays):
    """APACHE score and predicted hospital mortality (first result row per stay; -1 means not available)."""
    apache = in_chunks(con, """
        SELECT patientunitstayid, apachescore, predictedhospitalmortality FROM apachePatientResult
        WHERE patientunitstayid IN ({ids}) ORDER BY apachepatientresultsid""", stays)
    apache = apache.drop_duplicates("patientunitstayid").set_index("patientunitstayid")
    apache = apache.apply(pd.to_numeric, errors="coerce")
    return apache.where(apache >= 0).add_prefix("apache_")


def presence_features(con, stays, labs, window):
    """Which measurements were taken, how often and when. No measured value is used."""
    out = pd.DataFrame(index=pd.Index(sorted(stays), name="patientunitstayid"))
    per_stay = labs.groupby("patientunitstayid").agg(lab_n_distinct=("lab", "nunique"), lab_n_rows=("n_rows", "sum"),
                                                     lab_first_offset=("first_offset", "min"))
    hours = in_chunks(con, f"""
        SELECT l.patientunitstayid, COUNT(DISTINCT CAST(l.labresultoffset / 60 AS INTEGER)) AS lab_n_hours
        FROM lab l JOIN patient p USING (patientunitstayid)
        WHERE l.patientunitstayid IN ({{ids}})
          AND l.labresultoffset BETWEEN 0 AND LEAST({window}, p.unitdischargeoffset)
        GROUP BY l.patientunitstayid""", stays).set_index("patientunitstayid")
    per_lab = {}
    for lab in LABS:
        one = labs[labs["lab"] == lab].set_index("patientunitstayid")
        per_lab[f"count_{slug(lab)}"] = one["n_rows"].reindex(out.index).fillna(0)
        per_lab[f"tfirst_{slug(lab)}"] = one["first_offset"].reindex(out.index)
        per_lab[f"ordered_{slug(lab)}"] = pd.Series(out.index.isin(one.index).astype(float), index=out.index)
    out = out.join(per_stay).join(hours).join(pd.DataFrame(per_lab))
    vitals = in_chunks(con, f"""
        SELECT v.patientunitstayid, COUNT(*) AS vital_n_rows,
               COUNT(DISTINCT CAST(v.observationoffset / 60 AS INTEGER)) AS vital_n_hours,
               MIN(v.observationoffset) AS vital_first_offset
        FROM vitalPeriodic v JOIN patient p USING (patientunitstayid)
        WHERE v.patientunitstayid IN ({{ids}})
          AND v.observationoffset BETWEEN 0 AND LEAST({window}, p.unitdischargeoffset)
        GROUP BY v.patientunitstayid""", stays).set_index("patientunitstayid")
    out = out.join(vitals)
    counts = [c for c in out.columns if c.startswith(("lab_n", "vital_n"))]
    out[counts] = out[counts].fillna(0)
    out["lab_repeat_rate"] = out["lab_n_rows"] / out["lab_n_distinct"].clip(lower=1)
    out["vital_density"] = out["vital_n_rows"] / out["vital_n_hours"].clip(lower=1)
    return out


def with_indicators(features):
    """Replace missing values by zero and add one missingness indicator per affected column."""
    missing = features.loc[:, features.isna().any()].isna().astype(int).add_suffix("_missing")
    return pd.concat([features.fillna(0), missing], axis=1).replace([np.inf, -np.inf], 0)


def cross_validate(features, y):
    """Out-of-fold predictions and per-fold AUC of an XGBoost model. Rows are one stay per patient."""
    X = features.to_numpy(dtype=float)
    oof, fold_auc = np.full(len(y), np.nan), []
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for train, test in folds.split(X, y):
        X_train, X_test = X[train].copy(), X[test].copy()
        if np.isnan(X).any():
            means = np.nan_to_num(np.nanmean(X_train, axis=0))
            X_train = np.where(np.isnan(X_train), means, X_train)
            X_test = np.where(np.isnan(X_test), means, X_test)
        oof[test] = xgb.XGBClassifier(**XGB_PARAMS).fit(X_train, y[train]).predict_proba(X_test)[:, 1]
        fold_auc.append(roc_auc_score(y[test], oof[test]))
    return oof, float(np.mean(fold_auc))


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan


def brier(y, p):
    return float(np.mean((p - y) ** 2)) if len(y) else np.nan


def ece(y, p, n_bins=10):
    """Expected calibration error over bins with equal numbers of predictions."""
    if len(y) == 0:
        return np.nan
    edges = np.unique(np.percentile(p, np.linspace(0, 100, n_bins + 1)))
    bins = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, max(len(edges) - 2, 0))
    return float(sum((bins == b).mean() * abs(y[bins == b].mean() - p[bins == b].mean()) for b in np.unique(bins)))


def bootstrap(statistic, n, n_boot):
    """Point estimates and 95% percentile intervals from resampling stays with replacement."""
    rng = np.random.default_rng(SEED)
    point = statistic(np.arange(n))
    draws = pd.DataFrame([statistic(rng.integers(0, n, n)) for _ in range(n_boot)])
    return point, {k: (draws[k].quantile(0.025), draws[k].quantile(0.975)) for k in point}


def estimate(point, interval, key, digits=3):
    return f"{point[key]:.{digits}f} [{interval[key][0]:.{digits}f}, {interval[key][1]:.{digits}f}]"


def performance(y, p, n_boot):
    point, interval = bootstrap(lambda i: {"auc": auc(y[i], p[i]), "brier": brier(y[i], p[i]), "ece": ece(y[i], p[i])},
                                len(y), n_boot)
    return {"AUC": estimate(point, interval, "auc"), "Brier": estimate(point, interval, "brier", 4),
            "ECE": estimate(point, interval, "ece", 4)}


def models(rep, con, min_los, windows, n_boot):
    """Full, APACHE and measurement-pattern models on one cohort."""
    cohort = build_cohort(con, min_los)
    stays, y = cohort.index.tolist(), cohort["died"].to_numpy()
    rep.h2(f"Stays of at least {min_los / 60:.0f} hours")
    rep.stat("Stays", f"{len(cohort):,}")
    rep.stat("Hospital mortality", f"{100 * y.mean():.1f}%")
    rep.stat("Stays without a hospital discharge status (counted as survivors)",
             f"{int(cohort['hospitaldischargestatus'].isna().sum()):,}")

    demo = demographics(cohort)
    apache = apache_features(con, stays).reindex(cohort.index)
    labs = lab_rows(con, stays, DAY)
    full = demo.join(vital_features(con, stays, DAY)).join(lab_features(labs)).join(apache)
    designs = {"Full model (values, first 24 h)": with_indicators(full),
               "APACHE score, APACHE prediction and demographics": with_indicators(demo.join(apache))}
    for window in windows:
        presence = presence_features(con, stays, labs if window == DAY else lab_rows(con, stays, window), window)
        presence = presence.reindex(cohort.index)
        designs[f"Measurement patterns only, first {window / 60:.0f} h"] = presence
        designs[f"APACHE and demographics + measurement patterns, first {window / 60:.0f} h"] = pd.concat(
            [designs["APACHE score, APACHE prediction and demographics"], presence], axis=1)

    rows, predictions = [], {}
    for name, design in designs.items():
        predictions[name], fold_auc = cross_validate(design, y)
        rows.append({"model": name, "features": design.shape[1], "mean fold AUC": round(fold_auc, 4),
                     **performance(y, predictions[name], n_boot)})
    rep.text(f"{N_FOLDS}-fold cross-validation; AUC, Brier score and expected calibration error of the pooled "
             f"out-of-fold predictions with 95% bootstrap intervals ({n_boot:,} resamples of stays).")
    rep.table(pd.DataFrame(rows))

    scored = apache["apache_predictedhospitalmortality"].notna().to_numpy()
    rep.stat("Stays with an APACHE prediction", pct(int(scored.sum()), len(cohort)))
    rep.stat("AUC of the APACHE prediction itself on these stays",
             f"{auc(y[scored], apache['apache_predictedhospitalmortality'].to_numpy()[scored]):.3f}")
    return cohort, y, predictions["Full model (values, first 24 h)"]


def low_variability(rep, con, cohort, y, p, n_boot):
    """Full-model performance in stays with repetitive SpO2 or heart-rate recordings."""
    rep.h2("Stays with low-variability vital signs")
    v = in_chunks(con, f"""
        SELECT patientunitstayid, COUNT({num('sao2')}) AS n_spo2,
               SUM(CASE WHEN ROUND({num('sao2')}, 0) = 100 THEN 1 ELSE 0 END) AS n_spo2_100,
               COUNT({num('heartrate')}) AS n_hr, COUNT(DISTINCT ROUND({num('heartrate')}, 0)) AS n_distinct_hr
        FROM vitalPeriodic WHERE patientunitstayid IN ({{ids}}) AND observationoffset BETWEEN 0 AND {DAY}
        GROUP BY patientunitstayid""", cohort.index).set_index("patientunitstayid").reindex(cohort.index).fillna(0)
    spo2 = (v["n_spo2_100"] > SPO2_CEILING_SHARE * v["n_spo2"]) & (v["n_spo2"] >= SPO2_MIN_READINGS)
    hr = (v["n_distinct_hr"] < HR_MAX_DISTINCT) & (v["n_hr"] >= HR_MIN_READINGS)
    low = (spo2 | hr).to_numpy()
    rep.text(f"A stay is flagged if more than {100 * SPO2_CEILING_SHARE:.0f}% of at least {SPO2_MIN_READINGS} SpO2 "
             f"readings in the first 24 h equal 100, or if at least {HR_MIN_READINGS} heart-rate readings take fewer "
             f"than {HR_MAX_DISTINCT} distinct values.")
    rep.stat("Flagged by SpO2", f"{int(spo2.sum()):,}")
    rep.stat("Flagged by heart rate", f"{int(hr.sum()):,}")

    def statistic(i):
        yi, pi, li = y[i], p[i], low[i]
        out = {"auc_low": auc(yi[li], pi[li]), "auc_other": auc(yi[~li], pi[~li]),
               "ece_low": ece(yi[li], pi[li]), "ece_other": ece(yi[~li], pi[~li])}
        return {**out, "auc_gap": out["auc_other"] - out["auc_low"]}

    point, interval = bootstrap(statistic, len(y), n_boot)
    rep.table(pd.DataFrame([
        {"stays": label, "n": int(mask.sum()), "% of cohort": round(100 * mask.mean(), 1),
         "mortality %": round(100 * y[mask].mean(), 1), "AUC": estimate(point, interval, f"auc_{key}"),
         "ECE": estimate(point, interval, f"ece_{key}", 4)}
        for label, key, mask in [("low variability", "low", low), ("other", "other", ~low)]]))
    rep.stat("AUC difference (other - low variability)", estimate(point, interval, "auc_gap"))


def by_ethnicity(rep, cohort, y, p, n_boot):
    """Full-model discrimination, calibration and error rates by recorded ethnicity."""
    rep.h2("Performance by ethnicity")
    group = cohort["ethnicity"].astype(object).where(cohort["ethnicity"].notna(), "Unknown")
    group = group.astype(str).str.strip().replace("", "Unknown").to_numpy()
    sizes = pd.Series(group).value_counts()
    names = sizes.index[sizes >= MIN_GROUP_SIZE].tolist()
    reference = names[0]
    threshold = np.percentile(p, 100 * (1 - y.mean()))
    positive = p >= threshold
    rep.text(f"Predictions at or above {threshold:.3f} count as positive, so that the share of positive predictions "
             f"equals the mortality rate. Differences are relative to the largest group ({reference}).")

    def statistic(i):
        yi, pi, flag, gi = y[i], p[i], positive[i], group[i]
        out = {}
        for g in names:
            m = gi == g
            out[f"auc {g}"], out[f"ece {g}"] = auc(yi[m], pi[m]), ece(yi[m], pi[m])
            out[f"tpr {g}"] = flag[m & (yi == 1)].mean() if (m & (yi == 1)).any() else np.nan
            out[f"fpr {g}"] = flag[m & (yi == 0)].mean() if (m & (yi == 0)).any() else np.nan
        for g in names[1:]:
            for k in ("auc", "tpr", "ece"):
                out[f"d{k} {g}"] = out[f"{k} {g}"] - out[f"{k} {reference}"]
        return out

    point, interval = bootstrap(statistic, len(y), n_boot)
    rows = []
    for g in names:
        m = group == g
        row = {"ethnicity": g, "n": int(m.sum()), "deaths": int(y[m].sum()), "mortality %": round(100 * y[m].mean(), 1),
               "AUC": estimate(point, interval, f"auc {g}"), "sensitivity": estimate(point, interval, f"tpr {g}"),
               "false-positive rate": estimate(point, interval, f"fpr {g}"), "ECE": estimate(point, interval, f"ece {g}", 4)}
        for k, label in [("auc", "AUC"), ("tpr", "sensitivity"), ("ece", "ECE")]:
            row[f"{label} difference"] = "" if g == reference else estimate(point, interval, f"d{k} {g}", 4 if k == "ece" else 3)
        rows.append(row)
    rep.stat("Overall AUC", f"{auc(y, p):.3f}")
    rep.table(pd.DataFrame(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True, help="directory with the eICU-CRD CSV files")
    ap.add_argument("--db-path", help="DuckDB file (default: <data-dir>/eicu.duckdb)")
    ap.add_argument("--out", default="reports/eicu_stage3_mortality.md")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    con = connect(args.data_dir, args.db_path)
    rep = Report()
    rep.h1("Stage 3: mortality prediction in eICU-CRD")
    cohort, y, p = models(rep, con, MIN_LOS, [MIN_LOS, DAY], args.n_boot)
    low_variability(rep, con, cohort, y, p, args.n_boot)
    by_ethnicity(rep, cohort, y, p, args.n_boot)
    models(rep, con, DAY, [DAY], args.n_boot)
    rep.save(args.out)


if __name__ == "__main__":
    main()
