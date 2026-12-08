"""Stage 1: data quality audit of eICU-CRD."""

from __future__ import annotations

import argparse

import pandas as pd

from eicu_common import (APACHE_FIELDS, CLINICAL_TABLES, DIED, TABLES, Report, connect, hospital_coverage, num, pct,
                         scalar, sql)

PATIENT_FIELDS = ["gender", "age", "ethnicity", "admissionheight", "admissionweight", "unitadmitsource",
                  "apacheadmissiondx", "unitdischargestatus", "hospitaldischargestatus"]
HOSPITAL_LABS = ["sodium", "potassium", "creatinine", "lactate", "troponin - i", "troponin - t", "bnp"]
MIN_RESULTS_PER_HOSPITAL = 30
REPEATED_VITALS = {"heartrate": "heart rate", "sao2": "SpO2", "systemicmean": "invasive mean arterial pressure"}
RUN_MIN_READINGS = 20
RUN_MIN_MINUTES = 120
LOW_COVERAGE = 5


def conformance(rep, con):
    rep.h2("Conformance")
    rep.table(pd.DataFrame({"table": TABLES, "rows": [scalar(con, f"SELECT COUNT(*) FROM {t}") for t in TABLES]}))

    counts = sql(con, "SELECT " + ", ".join(
        f"COUNT({num(f)}) AS n_{f}, COUNT(CASE WHEN {num(f)} = -1 THEN 1 END) AS s_{f}" for f in APACHE_FIELDS)
        + " FROM apacheApsVar").iloc[0]
    sentinel = pd.DataFrame({"field": APACHE_FIELDS, "values": [int(counts[f"n_{f}"]) for f in APACHE_FIELDS],
                             "equal to -1": [int(counts[f"s_{f}"]) for f in APACHE_FIELDS]})
    sentinel["%"] = (100 * sentinel["equal to -1"] / sentinel["values"]).round(1)
    rep.text("`apacheApsVar` entries equal to -1 (not measured):")
    rep.table(sentinel)
    rep.stat("Entries equal to -1", f"{sentinel['equal to -1'].sum():,} across "
                                    f"{(sentinel['equal to -1'] > 0).sum()} of {len(APACHE_FIELDS)} fields")

    labs = sql(con, f"SELECT COUNT(*) AS n, COUNT(labresult) AS present, COUNT({num('labresult')}) AS numeric FROM lab").iloc[0]
    rep.stat("Laboratory results missing", pct(int(labs["n"] - labs["present"]), int(labs["n"])))
    rep.stat("Laboratory results present but not numeric", pct(int(labs["present"] - labs["numeric"]), int(labs["n"])))
    ages = sql(con, f"""SELECT COUNT(*) AS n, COUNT(CASE WHEN CAST(age AS VARCHAR) LIKE '>%' THEN 1 END) AS capped,
                        COUNT({num('age')}) AS numeric, COUNT(age) AS present FROM patient""").iloc[0]
    rep.stat("Age recorded as `> 89`", pct(int(ages["capped"]), int(ages["n"])))
    rep.stat("Age neither numeric nor `> 89`", pct(int(ages["present"] - ages["numeric"] - ages["capped"]), int(ages["n"])))
    orphans = {t: scalar(con, f"SELECT COUNT(DISTINCT patientunitstayid) FROM {t} "
                              f"WHERE patientunitstayid NOT IN (SELECT patientunitstayid FROM patient)") for t in TABLES[1:]}
    rep.stat("Stay identifiers without a `patient` row", {t: n for t, n in orphans.items() if n} or "none")


def completeness(rep, con):
    rep.h2("Completeness")
    stays = scalar(con, "SELECT COUNT(*) FROM patient")
    missing = sql(con, "SELECT " + ", ".join(
        f"COUNT(*) - COUNT(NULLIF(TRIM(CAST({f} AS VARCHAR)), '')) AS {f}" for f in PATIENT_FIELDS) + " FROM patient").iloc[0]
    rep.text("Missing values in `patient`:")
    rep.table(pd.DataFrame({"field": PATIENT_FIELDS, "missing": missing.astype(int).to_numpy(),
                            "%": (100 * missing / stays).astype(float).round(2).to_numpy()}))

    tables = CLINICAL_TABLES + ["note", "apacheApsVar", "apachePatientResult"]
    covered = [scalar(con, f"SELECT COUNT(DISTINCT patientunitstayid) FROM {t} "
                           f"WHERE patientunitstayid IN (SELECT patientunitstayid FROM patient)") for t in tables]
    rep.text("Stays with at least one row:")
    rep.table(pd.DataFrame({"table": tables, "stays": covered, "%": [round(100 * n / stays, 1) for n in covered]}))
    valid = scalar(con, f"SELECT COUNT(DISTINCT patientunitstayid) FROM apachePatientResult "
                        f"WHERE {num('predictedhospitalmortality')} >= 0")
    rep.stat("Stays with an APACHE mortality prediction", pct(valid, stays))


def consistency(rep, con):
    rep.h2("Consistency")
    rows = []
    for lab in HOSPITAL_LABS:
        medians = sql(con, f"""
            SELECT p.hospitalid, MEDIAN({num('l.labresult')}) AS median
            FROM lab l JOIN patient p USING (patientunitstayid)
            WHERE LOWER(CAST(l.labname AS VARCHAR)) = '{lab}' AND {num('l.labresult')} > 0
            GROUP BY p.hospitalid HAVING COUNT(*) >= {MIN_RESULTS_PER_HOSPITAL}""")["median"]
        if len(medians):
            rows.append({"laboratory test": lab, "hospitals": len(medians), "lowest median": round(medians.min(), 3),
                         "highest median": round(medians.max(), 3), "ratio": round(medians.max() / medians.min(), 1)})
    rep.text(f"Hospital medians of positive results, hospitals with at least {MIN_RESULTS_PER_HOSPITAL} results:")
    rep.table(pd.DataFrame(rows))


def plausibility(rep, con):
    rep.h2("Plausibility")
    rows = []
    for column, label in REPEATED_VITALS.items():
        r = sql(con, f"""
            WITH v AS (
                SELECT patientunitstayid, observationoffset, {num(column)} AS val,
                       LAG({num(column)}) OVER (PARTITION BY patientunitstayid ORDER BY observationoffset) AS previous
                FROM vitalPeriodic WHERE {column} IS NOT NULL AND observationoffset IS NOT NULL),
            marked AS (
                SELECT *, SUM(CASE WHEN previous IS NULL OR val != previous THEN 1 ELSE 0 END)
                          OVER (PARTITION BY patientunitstayid ORDER BY observationoffset) AS run FROM v),
            runs AS (
                SELECT patientunitstayid, COUNT(*) AS readings,
                       MAX(observationoffset) - MIN(observationoffset) AS minutes
                FROM marked GROUP BY patientunitstayid, run),
            long AS (SELECT * FROM runs WHERE readings > {RUN_MIN_READINGS} AND minutes > {RUN_MIN_MINUTES})
            SELECT (SELECT COUNT(*) FROM runs) AS runs, COUNT(*) AS long_runs,
                   COUNT(DISTINCT patientunitstayid) AS stays, MEDIAN(minutes) AS median_minutes,
                   QUANTILE_CONT(minutes, 0.95) AS p95_minutes, MAX(minutes) AS max_minutes FROM long""").iloc[0]
        rows.append({"vital sign": label, "runs": int(r["runs"]), "long runs": int(r["long_runs"]), "stays": int(r["stays"]),
                     "median minutes": r["median_minutes"], "95th percentile": r["p95_minutes"], "longest": r["max_minutes"]})
    rows = pd.DataFrame(rows)
    rows.iloc[:, 4:] = rows.iloc[:, 4:].apply(pd.to_numeric, errors="coerce").round(0)
    rep.text(f"Runs of one repeated value in `vitalPeriodic`; a long run has more than {RUN_MIN_READINGS} consecutive "
             f"readings over more than {RUN_MIN_MINUTES} minutes:")
    rep.table(rows)

    apache = sql(con, f"""
        SELECT apacheversion, UPPER(CAST(actualhospitalmortality AS VARCHAR)) = 'EXPIRED' AS died,
               {num('predictedhospitalmortality')} AS predicted
        FROM apachePatientResult
        WHERE actualhospitalmortality IS NOT NULL AND {num('predictedhospitalmortality')} IS NOT NULL""")
    rows = []
    for version, a in [("all", apache)] + list(apache.groupby("apacheversion")):
        scored = a[a["predicted"] >= 0]
        rows.append({"APACHE version": version, "rows": len(a), "rows with prediction -1": len(a) - len(scored),
                     "SMR, -1 kept": round(a["died"].mean() / a["predicted"].mean(), 2),
                     "SMR, -1 removed": round(scored["died"].mean() / scored["predicted"].mean(), 2)})
    rep.text("Standardised mortality ratio (observed over mean predicted hospital mortality) in `apachePatientResult`:")
    rep.table(pd.DataFrame(rows))

    hospitals = sql(con, f"""
        SELECT hospitalid, COUNT(*) AS stays, SUM(CAST({DIED} AS INTEGER)) AS deaths,
               ROUND(100 * AVG(CAST(NULLIF(TRIM(CAST(hospitaldischargestatus AS VARCHAR)), '') IS NULL AS INTEGER)), 1)
                   AS "% discharge status missing"
        FROM patient GROUP BY hospitalid ORDER BY stays DESC""")
    rep.text("Hospitals without a recorded death:")
    rep.table(hospitals[hospitals["deaths"] == 0])


def uniqueness(rep, con):
    rep.h2("Uniqueness")
    rep.stat("Duplicate `patientunitstayid` in `patient`",
             scalar(con, "SELECT COUNT(*) - COUNT(DISTINCT patientunitstayid) FROM patient"))
    stays = sql(con, "SELECT COUNT(*) AS n FROM patient GROUP BY uniquepid")["n"]
    rep.stat("Patients with more than one stay", pct(int((stays > 1).sum()), len(stays)))
    lab = sql(con, """SELECT COUNT(*) AS n, COUNT(*) - COUNT(DISTINCT (patientunitstayid, labresultoffset, labname, labresult))
                      AS duplicates FROM lab WHERE labresult IS NOT NULL""").iloc[0]
    rep.stat("Laboratory rows repeating stay, time, test and result", pct(int(lab["duplicates"]), int(lab["n"])))


def timeliness(rep, con):
    rep.h2("Timeliness")
    rep.table(sql(con, "SELECT hospitaldischargeyear AS \"discharge year\", COUNT(*) AS stays FROM patient GROUP BY 1 ORDER BY 1"))
    rows = []
    for table, offset in [("lab", "labresultoffset"), ("vitalPeriodic", "observationoffset")]:
        r = sql(con, f"""
            SELECT COUNT(*) AS n, COUNT(CASE WHEN t.{offset} < 0 THEN 1 END) AS before,
                   COUNT(CASE WHEN t.{offset} > p.unitdischargeoffset THEN 1 END) AS after
            FROM {table} t JOIN patient p USING (patientunitstayid)""").iloc[0]
        rows.append({"table": table, "rows": int(r["n"]), "% before unit admission": round(100 * r["before"] / r["n"], 1),
                     "% after unit discharge": round(100 * r["after"] / r["n"], 1)})
    rep.table(pd.DataFrame(rows))


def representativeness(rep, con):
    rep.h2("Representativeness")
    coverage = hospital_coverage(con)
    stays = coverage["stays"].sort_values(ascending=False)
    rep.stat("Hospitals", len(stays))
    rep.stat("Stays per hospital", f"median {stays.median():.0f}, range {stays.min()} to {stays.max()}")
    rep.stat("Stays from the ten largest hospitals", pct(int(stays.head(10).sum()), int(stays.sum())))
    tables = coverage[CLINICAL_TABLES]
    rep.table(pd.DataFrame({"hospitals without any row": (tables == 0).sum(),
                            f"hospitals below {LOW_COVERAGE}% of stays": (tables < LOW_COVERAGE).sum()})
              .rename_axis("table").reset_index())
    rep.stat(f"Hospitals with at least one clinical table below {LOW_COVERAGE}% of stays",
             pct(int((tables < LOW_COVERAGE).any(axis=1).sum()), len(tables)))
    for field in ["gender", "ethnicity", "unittype"]:
        counts = sql(con, f"SELECT COALESCE(CAST({field} AS VARCHAR), '(missing)') AS {field}, COUNT(*) AS stays "
                          f"FROM patient GROUP BY 1 ORDER BY 2 DESC, 1")
        counts["%"] = (100 * counts["stays"] / counts["stays"].sum()).round(1)
        rep.table(counts)


def informativeness(rep, con):
    rep.h2("Informativeness")
    note = sql(con, """
        SELECT COUNT(*) AS records, COUNT(DISTINCT patientunitstayid) AS stays,
               COUNT(DISTINCT CAST(notetext AS VARCHAR)) AS distinct_texts,
               COUNT(*) - COUNT(NULLIF(TRIM(CAST(notetext AS VARCHAR)), '')) AS empty FROM note""").iloc[0]
    rep.stat("Stays with a `note` record", pct(int(note["stays"]), scalar(con, "SELECT COUNT(*) FROM patient")))
    rep.stat("`note` records", f"{int(note['records']):,}")
    rep.stat("Distinct `notetext` values", f"{int(note['distinct_texts']):,}")
    rep.stat("Empty `notetext`", pct(int(note["empty"]), int(note["records"])))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True, help="directory with the eICU-CRD CSV files")
    ap.add_argument("--db-path", help="DuckDB file (default: <data-dir>/eicu.duckdb)")
    ap.add_argument("--out", default="reports/eicu_stage1_audit.md")
    args = ap.parse_args()

    con = connect(args.data_dir, args.db_path)
    rep = Report()
    rep.h1("Stage 1: audit of eICU-CRD")
    for section in (conformance, completeness, consistency, plausibility, uniqueness, timeliness, representativeness,
                    informativeness):
        section(rep, con)
    rep.save(args.out)


if __name__ == "__main__":
    main()
