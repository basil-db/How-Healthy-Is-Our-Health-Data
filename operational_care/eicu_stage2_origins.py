"""Stage 2: origins of the deviations found in eICU-CRD (mechanisms O3 to O5)."""

from __future__ import annotations

import argparse

import pandas as pd

from eicu_common import ABG_FIELDS, CLINICAL_TABLES, DAY, DIED, Report, connect, hospital_coverage, num, pct, sql

N_GROUPS = 5


def hospital_infrastructure(rep, con):
    rep.h2("O3: availability of clinical tables by hospital")
    coverage = hospital_coverage(con)
    rep.text("Percentage of a hospital's stays with at least one row, across hospitals:")
    rep.table(coverage[CLINICAL_TABLES].describe().loc[["min", "25%", "50%", "75%", "max"]].T.round(1)
              .rename_axis("table").reset_index())
    silent = coverage[coverage["medication"] == 0]
    rep.stat("Hospitals without medication records", pct(len(silent), len(coverage)))
    rep.stat("Stays at these hospitals", f"{int(silent['stays'].sum()):,} (median {silent['stays'].median():.0f} per hospital)")
    rep.text("Coverage of the other tables at these hospitals (median %):")
    rep.table(silent[[t for t in CLINICAL_TABLES if t != "medication"]].median().round(1).rename("median %")
              .rename_axis("table").reset_index())


def apache_and_early_death(rep, con):
    rep.h2("O4: APACHE availability and early death")
    stays = sql(con, f"""
        SELECT {DIED} AS died, {num('unitdischargeoffset')} AS los,
               patientunitstayid IN (SELECT patientunitstayid FROM apachePatientResult
                                     WHERE {num('predictedhospitalmortality')} >= 0) AS scored
        FROM patient""")
    stays["early_death"] = stays["died"] & (stays["los"] < DAY)
    rows = [{"stays": label, "n": len(s), "mortality %": round(100 * s["died"].mean(), 1),
             "% unit stay under 24 h": round(100 * (s["los"] < DAY).mean(), 1),
             "% died with unit stay under 24 h": round(100 * s["early_death"].mean(), 1)}
            for label, s in [("with APACHE prediction", stays[stays["scored"]]),
                             ("without APACHE prediction", stays[~stays["scored"]]), ("all", stays)]]
    rep.table(pd.DataFrame(rows))
    early = stays[stays["early_death"]]
    rep.stat("Deaths with a unit stay under 24 h that have no APACHE prediction", pct(int((~early["scored"]).sum()), len(early)))


def measurement_and_mortality(rep, con):
    rep.h2("O5: what is measured and mortality")
    abg = sql(con, f"""
        SELECT {' AND '.join(f"{num('a.' + f)} = -1" for f in ABG_FIELDS)} AS absent, {DIED} AS died
        FROM apacheApsVar a LEFT JOIN patient p USING (patientunitstayid)""")
    abg["absent"] = abg["absent"].fillna(False).astype(bool)
    table = abg.groupby("absent")["died"].agg(stays="size", mortality="mean").rename(index={False: "recorded", True: "not recorded"})
    table["mortality"] = (100 * table["mortality"]).round(1)
    rep.text("Arterial blood gas in the APACHE variables (FiO2, PaO2, PaCO2 and pH all -1 means not recorded):")
    rep.table(table.rename(columns={"mortality": "mortality %"}).rename_axis("arterial blood gas").reset_index())

    labs = sql(con, f"""
        WITH counts AS (
            SELECT p.patientunitstayid, {DIED} AS died,
                   COUNT(DISTINCT LOWER(CAST(l.labname AS VARCHAR))) AS tests
            FROM patient p LEFT JOIN lab l USING (patientunitstayid)
            WHERE p.unitdischargeoffset > 0 GROUP BY p.patientunitstayid, died)
        SELECT *, NTILE({N_GROUPS}) OVER (ORDER BY tests, patientunitstayid) AS grp FROM counts""")
    table = labs.groupby("grp").agg(stays=("died", "size"), fewest=("tests", "min"), most=("tests", "max"),
                                    mortality=("died", "mean"))
    table["mortality"] = (100 * table["mortality"]).round(1)
    rep.text(f"Mortality by number of distinct laboratory tests during the stay ({N_GROUPS} groups of equal size):")
    rep.table(table.rename(columns={"fewest": "fewest tests", "most": "most tests", "mortality": "mortality %"})
              .rename_axis("group").reset_index())
    none = labs[labs["tests"] == 0]
    rep.stat("Stays without any laboratory result", f"{len(none):,}, mortality {100 * none['died'].mean():.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True, help="directory with the eICU-CRD CSV files")
    ap.add_argument("--db-path", help="DuckDB file (default: <data-dir>/eicu.duckdb)")
    ap.add_argument("--out", default="reports/eicu_stage2_origins.md")
    args = ap.parse_args()

    con = connect(args.data_dir, args.db_path)
    rep = Report()
    rep.h1("Stage 2: origins of the deviations in eICU-CRD")
    hospital_infrastructure(rep, con)
    apache_and_early_death(rep, con)
    measurement_and_mortality(rep, con)
    rep.save(args.out)


if __name__ == "__main__":
    main()
