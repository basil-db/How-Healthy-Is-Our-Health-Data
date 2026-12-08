"""Consolidate the per-file FAERS parquet tables into one report, drug and reaction table.

Only the columns used by the analyses are kept. openFDA harmonised fields are stored as
JSON arrays; the first element is kept.
"""

from __future__ import annotations

import argparse
import os

import duckdb

REPORT_COLUMNS = [
    "safetyreportid", "safetyreportversion", "receivedate", "receiptdate",
    "serious", "seriousnessdeath", "seriousnesshospitalization", "seriousnesslifethreatening",
    "seriousnessdisabling", "seriousnesscongenitalanomali",
    "reporttype", "occurcountry", "primarysourcecountry",
    "primarysource_qualification", "primarysource_reportercountry",
    "primarysource_literaturereference", "reportduplicate", "duplicate",
    "patient_patientsex", "patient_patientonsetage", "patient_patientonsetageunit",
    "patient_patientweight", "patient_patientagegroup",
    "patient_summary_narrativeincludeclinical",
]
OPENFDA_COLUMNS = ["drug_openfda_generic_name", "drug_openfda_brand_name"]
DRUG_COLUMNS = [
    "safetyreportid", "drug_medicinalproduct", "drug_drugcharacterization",
    "drug_drugindication", "drug_drugdosagetext", "drug_drugadministrationroute",
    "drug_drugstartdate", "drug_drugenddate", "drug_actiondrug",
    "drug_activesubstance_activesubstancename",
] + OPENFDA_COLUMNS
REACTION_COLUMNS = ["safetyreportid", "reaction_reactionmeddrapt", "reaction_reactionoutcome"]


def select_clause(columns, available):
    parts = []
    for col in columns:
        if col not in available:
            parts.append(f'NULL AS "{col}"')
        elif col in OPENFDA_COLUMNS:
            parts.append(
                f"""CASE WHEN "{col}" LIKE '[%' THEN json_extract_string("{col}", '$[0]') """
                f"""ELSE "{col}" END AS "{col}\""""
            )
        else:
            parts.append(f'"{col}"')
    return ", ".join(parts)


def consolidate(con, pattern, columns, out_path):
    source = f"read_parquet('{pattern}', union_by_name=true)"
    available = set(con.execute(f"DESCRIBE SELECT * FROM {source}").fetchdf()["column_name"])
    con.execute(f"COPY (SELECT {select_clause(columns, available)} FROM {source}) "
                f"TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_path}')").fetchone()[0]
    print(f"{out_path}: {n:,} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True,
                        help="directory with *_report.parquet, *_drug.parquet, *_reaction.parquet")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--memory-limit", default="4GB")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{args.memory_limit}'")
    con.execute(f"SET temp_directory = '{args.out_dir}'")
    for name, columns in (("report", REPORT_COLUMNS), ("drug", DRUG_COLUMNS),
                          ("reaction", REACTION_COLUMNS)):
        consolidate(con, os.path.join(args.data_dir, f"*_{name}.parquet"), columns,
                    os.path.join(args.out_dir, f"all_{name}.parquet"))


if __name__ == "__main__":
    main()
