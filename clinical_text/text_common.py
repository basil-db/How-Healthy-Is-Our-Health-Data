"""Shared helpers for the CARMEN-I and MIMIC-IV-Note analyses."""

from __future__ import annotations

import os
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

CARMEN_VERSIONS = ("masked", "replaced")
CARMEN_LAYERS = ("anon", "ner")
REPORT_TYPES = {"IR": "radiology report", "IA": "discharge report", "IT": "transfer report",
                "IE": "death report", "CC": "progress note"}
SECTIONED_TYPES = {"IA", "IT"}
FILENAME = re.compile(r"CARMEN-I_(?P<report_type>IR|IE|CC|IA|IT)(?:_(?P<section>[A-Z_]+?))?_(?P<number>\d+)")
NER_LABELS = ["ENFERMEDAD", "SINTOMA", "PROCEDIMIENTO", "FARMACO", "SPECIES", "HUMANO"]
TOKEN = re.compile(r"\w+|[^\w\s]")

MIMIC_TABLES = {"discharge": "note", "radiology": "note", "radiology_detail": "note",
                "admissions": "hosp", "patients": "hosp", "diagnoses_icd": "hosp"}
CMR_MEASURES = [
    "AIDS", "ALCOHOL", "ANEMDEF", "AUTOIMMUNE", "BLDLOSS", "CANCER_LEUK", "CANCER_LYMPH", "CANCER_METS",
    "CANCER_NSITU", "CANCER_SOLID", "CBVD", "COAG", "DEMENTIA", "DEPRESS", "DIAB_CX", "DIAB_UNCX", "DRUG_ABUSE",
    "HF", "HTN_CX", "HTN_UNCX", "LIVER_MLD", "LIVER_SEV", "LUNG_CHRONIC", "NEURO_MOVT", "NEURO_OTH", "NEURO_SEIZ",
    "OBESE", "PARALYSIS", "PERIVASC", "PSYCHOSES", "PULMCIRC", "RENLFL_MOD", "RENLFL_SEV", "THYROID_HYPO",
    "THYROID_OTH", "ULCER_PEPTIC", "VALVE", "WGHTLOSS",
]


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


def wilson_interval(successes, n, confidence=0.95):
    """Wilson score interval for a proportion."""
    z = norm.ppf(1 - (1 - confidence) / 2)
    p = successes / n
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def parse_filename(name):
    """Report type, section and number of a CARMEN-I file name, or None if it does not follow the scheme."""
    match = FILENAME.fullmatch(name)
    if match is None or (match["section"] is None) == (match["report_type"] in SECTIONED_TYPES):
        return None
    return {"report_type": match["report_type"], "section": match["section"] or "", "number": int(match["number"])}


def load_mappings(root):
    """CARMEN1_mappings.tsv with report type, section and source report of every file."""
    mp = pd.read_csv(Path(root) / "CARMEN1_mappings.tsv", sep="\t")
    parsed = pd.DataFrame([parse_filename(name) or {} for name in mp["filename"]], index=mp.index,
                          columns=["report_type", "section", "number"])
    mp = pd.concat([mp, parsed], axis=1)
    mp["annotated"] = mp["ner_annotations"].astype(str).str.lower() == "true"
    sectioned = mp["report_type"].isin(SECTIONED_TYPES)
    mp["report"] = mp["filename"].where(~sectioned, mp["report_type"] + "_" + mp["number"].astype("Int64").astype(str))
    return mp


def load_texts(root, version):
    folder = Path(root) / "txt" / version
    return {p.stem: p.read_text(encoding="utf-8", errors="replace") for p in sorted(folder.glob("*.txt"))}


def parse_ann(path):
    """Text-bound annotations of a brat file; discontinuous spans are kept as their outer envelope."""
    annotations = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if not line.startswith("T") or len(parts) < 3 or " " not in parts[1]:
            continue
        label, offsets = parts[1].split(" ", 1)
        try:
            fragments = [tuple(int(x) for x in fragment.split()) for fragment in offsets.split(";")]
            start, end = min(f[0] for f in fragments), max(f[1] for f in fragments)
        except (ValueError, IndexError):
            continue
        annotations.append({"id": parts[0], "label": label, "start": start, "end": end, "text": parts[2],
                            "discontinuous": len(fragments) > 1})
    return annotations


def load_annotations(root, version, layer):
    folder = Path(root) / "ann" / version / layer
    return {p.stem: parse_ann(p) for p in sorted(folder.glob("*.ann"))}


def annotation_table(annotations):
    rows = [{"file": stem, **a} for stem, anns in annotations.items() for a in anns]
    table = pd.DataFrame(rows, columns=["file", "id", "label", "start", "end", "text", "discontinuous"])
    table["string"] = table["text"].str.strip().str.lower()
    return table


def find_csv(folder, name):
    for path in (Path(folder) / f"{name}.csv.gz", Path(folder) / f"{name}.csv"):
        if path.exists():
            return path
    raise FileNotFoundError(f"{name}.csv(.gz) not found in {folder}")


def connect(note_dir, hosp_dir, db_path=None):
    """Open the DuckDB database, importing the MIMIC-IV-Note and MIMIC-IV hosp tables that are not yet in it."""
    con = duckdb.connect(str(db_path or Path(note_dir) / "mimic_note.duckdb"))
    present = {name for (name,) in con.execute("SHOW TABLES").fetchall()}
    for table, module in MIMIC_TABLES.items():
        if table in present:
            continue
        path = find_csv(note_dir if module == "note" else hosp_dir, table)
        print(f"Importing {path.name}")
        types = ", types={'icd_code': 'VARCHAR'}" if table == "diagnoses_icd" else ""
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM read_csv_auto('{path}', header=true{types})")
    return con


def sql(con, query):
    return con.execute(query).fetchdf()


def scalar(con, query):
    return con.execute(query).fetchone()[0]


def text_groups(con, table):
    """Temporary table <table>_text: how many notes and patients share each note's text (case, whitespace ignored)."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE {table}_text AS
        WITH hashed AS (
            SELECT note_id, subject_id, md5(regexp_replace(lower(text), '\\s+', ' ', 'g')) AS h
            FROM {table} WHERE text IS NOT NULL),
        grouped AS (SELECT h, COUNT(*) AS copies, COUNT(DISTINCT subject_id) AS patients FROM hashed GROUP BY h)
        SELECT note_id, subject_id, h, copies, patients FROM hashed JOIN grouped USING (h)""")


def normalise_code(code):
    return re.sub(r"[^A-Z0-9]", "", str(code).upper())


def load_cmr(path):
    """ICD-10-CM codes of each Elixhauser comorbidity measure, from the AHRQ CMR reference workbook."""
    sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=str)
    for sheet in sheets.values():
        cells = sheet.apply(lambda col: col.str.strip().str.upper().str.removeprefix("CMR_"))
        header = cells.isin(CMR_MEASURES).sum(axis=1)
        if header.max() == len(CMR_MEASURES):
            row = header.idxmax()
            flags = sheet.iloc[row + 1:].set_axis(cells.loc[row], axis=1)
            codes = flags.iloc[:, 0].map(normalise_code)
            return {m: set(codes[~flags[m].fillna("0").str.strip().isin(["", "0"])]) for m in CMR_MEASURES}
    raise ValueError(f"No sheet of {path} has the {len(CMR_MEASURES)} comorbidity measures as column headers")
