"""Shared loading and helper functions for the eICU-CRD analyses."""

from __future__ import annotations

import os
from pathlib import Path

import duckdb

TABLES = ["patient", "lab", "vitalPeriodic", "medication", "diagnosis", "nurseCharting", "treatment", "note",
          "apacheApsVar", "apachePatientResult"]
CLINICAL_TABLES = ["lab", "medication", "diagnosis", "vitalPeriodic", "nurseCharting", "treatment"]
APACHE_FIELDS = [
    "eyes", "verbal", "motor", "heartrate", "meanbp", "temperature", "respiratoryrate", "fio2", "pao2",
    "pco2", "ph", "sodium", "creatinine", "albumin", "bilirubin", "glucose", "hematocrit", "wbc", "bun", "urine",
]
ABG_FIELDS = ["fio2", "pao2", "pco2", "ph"]
DIED = "COALESCE(UPPER(CAST(hospitaldischargestatus AS VARCHAR)) = 'EXPIRED', FALSE)"
DAY = 1440


class Report:
    """Collects Markdown output."""

    def __init__(self):
        self.parts: list[str] = []

    def h1(self, title):
        self.parts.append(f"\n# {title}\n")

    def h2(self, title):
        self.parts.append(f"\n## {title}\n")

    def text(self, text):
        self.parts.append(text + "\n")

    def stat(self, label, value):
        self.parts.append(f"- **{label}:** {value}\n")

    def table(self, df, index=False):
        self.parts.append((df.to_markdown(index=index) if len(df) else "_(empty)_") + "\n")

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.parts))
        print(f"Report written to {path}")


def pct(num, denom):
    return "n/a" if denom == 0 else f"{num:,} of {denom:,} ({100 * num / denom:.1f}%)"


def connect(data_dir, db_path=None):
    """Open the DuckDB database, importing every eICU CSV that is not yet in it."""
    data_dir = Path(data_dir)
    con = duckdb.connect(str(db_path or data_dir / "eicu.duckdb"))
    present = {name.lower() for (name,) in con.execute("SHOW TABLES").fetchall()}
    for table in TABLES:
        if table.lower() in present:
            continue
        path = next((p for p in (data_dir / f"{table}.csv.gz", data_dir / f"{table}.csv") if p.exists()), None)
        if path is None:
            raise FileNotFoundError(f"{table}.csv(.gz) not found in {data_dir}")
        print(f"Importing {path.name}")
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM read_csv_auto('{path}', header=true, "
                    f"ignore_errors=true, sample_size=-1)")
    return con


def sql(con, query):
    return con.execute(query).fetchdf()


def scalar(con, query):
    return con.execute(query).fetchone()[0]


def num(column):
    return f"TRY_CAST({column} AS DOUBLE)"


def hospital_coverage(con):
    """Per hospital: number of stays and the percentage of stays with at least one row in each clinical table."""
    coverage = sql(con, "SELECT hospitalid, COUNT(DISTINCT patientunitstayid) AS stays FROM patient GROUP BY hospitalid")
    coverage = coverage.set_index("hospitalid")
    for table in CLINICAL_TABLES:
        covered = sql(con, f"""
            SELECT p.hospitalid, COUNT(DISTINCT t.patientunitstayid) AS n
            FROM patient p LEFT JOIN {table} t USING (patientunitstayid) GROUP BY p.hospitalid""")
        coverage[table] = 100 * covered.set_index("hospitalid")["n"] / coverage["stays"]
    return coverage
