"""Stage 1: data quality audit of MIMIC-IV-Note (discharge summaries and radiology reports)."""

from __future__ import annotations

import argparse
import re

import pandas as pd

from text_common import Report, connect, pct, scalar, sql, text_groups

NOTES = ["discharge", "radiology"]
COLUMNS = ["note_id", "subject_id", "hadm_id", "note_type", "note_seq", "charttime", "storetime", "text"]
SECTIONS = {
    "discharge": {
        "Service": r"service", "Allergies": r"allergies", "Chief Complaint": r"chief complaint",
        "Major Surgical or Invasive Procedure": r"major surgical or invasive procedure",
        "History of Present Illness": r"history of present illness", "Past Medical History": r"past medical history",
        "Social History": r"social history", "Family History": r"family history",
        "Physical Exam": r"physical exam(?:ination)?", "Pertinent Results": r"pertinent results",
        "Brief Hospital Course": r"(?:brief\s+)?hospital\s+course",
        "Medications on Admission": r"medications on admission", "Discharge Medications": r"discharge medications",
        "Discharge Disposition": r"discharge disposition", "Discharge Diagnosis": r"discharge diagnos[ie]s",
        "Discharge Condition": r"discharge condition", "Discharge Instructions": r"discharge instructions",
        "Followup Instructions": r"followup instructions",
    },
    "radiology": {"Examination": r"examination", "Indication": r"indication", "Technique": r"technique",
                  "Comparison": r"comparison", "Findings": r"findings", "Impression": r"impression"},
}
OTHER_HEADINGS = {"discharge": [r"attending", r"facility"], "radiology": []}
BATCH = 20_000


def per_file(con, checks):
    """One row per check, one column per note file; {t} in a query stands for the table."""
    return pd.DataFrame([{"check": label, **{t: scalar(con, query.format(t=t)) for t in NOTES}}
                         for label, query in checks])


def conformance(rep, con):
    rep.h2("Conformance")
    for t in NOTES:
        rep.stat(f"Columns as documented ({t})", list(sql(con, f"DESCRIBE {t}")["column_name"]) == COLUMNS)
    rep.table(per_file(con, [
        ("notes", "SELECT COUNT(*) FROM {t}"),
        ("duplicated note_id", "SELECT COUNT(*) - COUNT(DISTINCT note_id) FROM {t}"),
        ("note_id not subject_id-note_type-note_seq",
         "SELECT COUNT(*) FROM {t} WHERE note_id IS DISTINCT FROM concat(subject_id, '-', note_type, '-', note_seq)"),
        ("hadm_id linked to more than one patient",
         "SELECT COUNT(*) FROM (SELECT hadm_id FROM {t} WHERE hadm_id IS NOT NULL GROUP BY 1 "
         "HAVING COUNT(DISTINCT subject_id) > 1)"),
        ("(subject_id, hadm_id, note_seq) shared by several notes",
         "SELECT COUNT(*) FROM (SELECT 1 FROM {t} GROUP BY subject_id, hadm_id, note_seq HAVING COUNT(*) > 1)"),
        ("notes whose subject_id is not in patients",
         "SELECT COUNT(*) FROM {t} WHERE subject_id NOT IN (SELECT subject_id FROM patients)"),
        ("notes whose hadm_id is not in admissions",
         "SELECT COUNT(*) FROM {t} WHERE hadm_id IS NOT NULL AND hadm_id NOT IN (SELECT hadm_id FROM admissions)"),
    ]))
    rep.stat("note_id present in both files",
             scalar(con, "SELECT COUNT(*) FROM discharge WHERE note_id IN (SELECT note_id FROM radiology)"))
    rep.table(sql(con, " UNION ALL ".join(f"SELECT '{t}' AS file, note_type, COUNT(*) AS notes FROM {t} GROUP BY 2"
                                          for t in NOTES) + " ORDER BY 1, 3 DESC"))


def sections(con, table):
    """Listed sections per note; a section is empty if no letter or digit precedes the next template heading."""
    names = list(SECTIONS[table])
    patterns = list(SECTIONS[table].values()) + OTHER_HEADINGS[table]
    heading = re.compile(r"^[ \t]*(?:" + "|".join(f"({pattern})" for pattern in patterns) + r")\s*:",
                         re.IGNORECASE | re.MULTILINE)
    present, empty, n = [0] * len(names), [0] * len(names), 0
    cursor = con.execute(f"SELECT text FROM {table} WHERE text IS NOT NULL")
    while batch := cursor.fetchmany(BATCH):
        for (text,) in batch:
            n += 1
            found = [(m.lastindex - 1, m.start(), m.end()) for m in heading.finditer(text)]
            seen = set()
            for i, (section, _, body_start) in enumerate(found):
                if section in seen or section >= len(names):
                    continue
                seen.add(section)
                body_end = next((start for other, start, _ in found[i + 1:] if other != section), len(text))
                present[section] += 1
                empty[section] += not re.search(r"[A-Za-z0-9]", text[body_start:body_end])
    table = pd.DataFrame({"section": names, "present": present, "empty": empty})
    table.insert(2, "present %", (100 * table["present"] / n).round(1))
    table["empty % of present"] = (100 * table["empty"] / table["present"]).round(1)
    return table


def completeness(rep, con):
    rep.h2("Completeness")
    missing = pd.DataFrame({t: sql(con, "SELECT " + ", ".join(f"COUNT(*) - COUNT({c}) AS {c}" for c in COLUMNS)
                                   + f" FROM {t}").iloc[0] for t in NOTES})
    rep.text("Missing values per column:")
    rep.table(missing.rename_axis("column").reset_index())
    rep.table(per_file(con, [("notes with empty text",
                              "SELECT COUNT(*) FROM {t} WHERE text IS NULL OR trim(text) = ''")]))
    for t in NOTES:
        rep.text(f"Sections of {t} notes (a section is empty if it contains no letter or digit before the next "
                 "heading of the note template):")
        rep.table(sections(con, t))

    n_adm = scalar(con, "SELECT COUNT(*) FROM admissions")
    with_summary = scalar(con, "SELECT COUNT(*) FROM admissions WHERE hadm_id IN (SELECT hadm_id FROM discharge)")
    uncoded = scalar(con, "SELECT COUNT(*) FROM admissions WHERE hadm_id NOT IN (SELECT hadm_id FROM diagnoses_icd)")
    rep.stat("Admissions with a discharge summary", pct(with_summary, n_adm))
    rep.stat("Admissions with more than one discharge summary",
             scalar(con, "SELECT COUNT(*) FROM (SELECT hadm_id FROM discharge WHERE hadm_id IS NOT NULL GROUP BY 1 "
                         "HAVING COUNT(*) > 1)"))
    rep.stat("Admissions without a diagnosis code", pct(uncoded, n_adm))
    rep.stat("Admissions with a discharge summary and without a diagnosis code",
             scalar(con, "SELECT COUNT(DISTINCT hadm_id) FROM discharge WHERE hadm_id IS NOT NULL "
                         "AND hadm_id NOT IN (SELECT hadm_id FROM diagnoses_icd)"))


def consistency(rep, con):
    rep.h2("Consistency")
    rep.table(per_file(con, [
        ("storetime before charttime", "SELECT COUNT(*) FROM {t} WHERE storetime < charttime"),
        ("charttime before admission",
         "SELECT COUNT(*) FROM {t} JOIN admissions USING (hadm_id) WHERE charttime < admittime"),
        ("charttime after discharge",
         "SELECT COUNT(*) FROM {t} JOIN admissions USING (hadm_id) WHERE charttime > dischtime"),
        ("note_seq lower than in the preceding note of the admission (by charttime)",
         "SELECT COUNT(*) FROM (SELECT note_seq < LAG(note_seq) OVER (PARTITION BY subject_id, hadm_id "
         "ORDER BY charttime) AS lower FROM {t} WHERE hadm_id IS NOT NULL) WHERE lower"),
    ]))


def plausibility(rep, con):
    rep.h2("Plausibility")
    midnight = "COUNT(*) FILTER (WHERE CAST({c} AS TIMESTAMP) = date_trunc('day', CAST({c} AS TIMESTAMP)))"
    for t in NOTES:
        row = con.execute(f"SELECT {midnight.format(c='charttime')}, COUNT(charttime), "
                          f"{midnight.format(c='storetime')}, COUNT(storetime) FROM {t}").fetchone()
        rep.stat(f"charttime at midnight ({t})", pct(row[0], row[1]))
        rep.stat(f"storetime at midnight ({t})", pct(row[2], row[3]))
    rep.text("Text length in characters:")
    rep.table(sql(con, " UNION ALL ".join(
        f"SELECT '{t}' AS file, MIN(LENGTH(text)) AS minimum, quantile_cont(LENGTH(text), 0.5) AS median, "
        f"quantile_cont(LENGTH(text), 0.95) AS p95, MAX(LENGTH(text)) AS maximum FROM {t}" for t in NOTES)))
    rep.table(per_file(con, [("notes with U+FFFD", "SELECT COUNT(*) FROM {t} WHERE contains(text, chr(65533))")]))


def uniqueness(rep, con):
    rep.h2("Uniqueness")
    for t in NOTES:
        text_groups(con, t)
    rep.text("Notes with the same text as another note (case and whitespace ignored):")
    rep.table(per_file(con, [
        ("notes", "SELECT COUNT(*) FROM {t}_text WHERE copies > 1"),
        ("groups", "SELECT COUNT(DISTINCT h) FROM {t}_text WHERE copies > 1"),
        ("largest group", "SELECT COALESCE(MAX(copies), 0) FROM {t}_text WHERE copies > 1"),
        ("groups within one patient", "SELECT COUNT(DISTINCT h) FROM {t}_text WHERE copies > 1 AND patients = 1"),
        ("groups across patients", "SELECT COUNT(DISTINCT h) FROM {t}_text WHERE patients > 1"),
        ("notes in groups across patients", "SELECT COUNT(*) FROM {t}_text WHERE patients > 1"),
    ]))


def timeliness(rep, con):
    rep.h2("Timeliness")
    hours = "date_diff('second', CAST(charttime AS TIMESTAMP), CAST(storetime AS TIMESTAMP)) / 3600.0"
    rep.text("Hours from charttime to storetime:")
    rep.table(sql(con, " UNION ALL ".join(
        f"SELECT '{t}' AS file, quantile_cont({hours}, 0.5) AS median, quantile_cont({hours}, 0.95) AS p95, "
        f"MAX({hours}) AS maximum FROM {t}" for t in NOTES)).round(1))


def representativeness(rep, con):
    rep.h2("Representativeness")
    per_patient = "(SELECT COUNT(*) AS n FROM {t} GROUP BY subject_id)"
    rep.table(per_file(con, [
        ("patients", "SELECT COUNT(DISTINCT subject_id) FROM {t}"),
        ("median notes per patient", "SELECT quantile_cont(n, 0.5) FROM " + per_patient),
        ("most notes for one patient", "SELECT MAX(n) FROM " + per_patient),
        ("patients without a note in the other file",
         "SELECT COUNT(DISTINCT subject_id) FROM {t} WHERE subject_id NOT IN "
         "(SELECT subject_id FROM discharge INTERSECT SELECT subject_id FROM radiology)"),
    ]))
    rep.text("Notes without an admission (hadm_id) by note type:")
    table = sql(con, " UNION ALL ".join(
        f"SELECT '{t}' AS file, note_type, COUNT(*) AS notes, COUNT(*) - COUNT(hadm_id) AS \"without hadm_id\" "
        f"FROM {t} GROUP BY 2" for t in NOTES) + " ORDER BY 1, 3 DESC")
    table["without hadm_id %"] = (100 * table["without hadm_id"] / table["notes"]).round(1)
    rep.table(table)


def informativeness(rep, con):
    rep.h2("Informativeness")
    count = "(LENGTH(text) - LENGTH(replace(text, '___', ''))) / 3"
    rep.text("De-identification placeholders (`___`) per note:")
    rep.table(sql(con, " UNION ALL ".join(
        f"SELECT '{t}' AS file, quantile_cont({count}, 0.5) AS median, quantile_cont({count}, 0.95) AS p95, "
        f"COUNT(*) FILTER (WHERE {count} = 0) AS \"notes without placeholder\" FROM {t}" for t in NOTES)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--note-dir", required=True, help="MIMIC-IV-Note note/ directory")
    ap.add_argument("--hosp-dir", required=True, help="MIMIC-IV hosp/ directory")
    ap.add_argument("--db", default=None, help="DuckDB file (default: <note-dir>/mimic_note.duckdb)")
    ap.add_argument("--out", default="reports/mimic_note_stage1_audit.md")
    args = ap.parse_args()

    con = connect(args.note_dir, args.hosp_dir, args.db)
    rep = Report()
    rep.h1("MIMIC-IV-Note: Stage 1 audit")
    conformance(rep, con)
    completeness(rep, con)
    consistency(rep, con)
    plausibility(rep, con)
    uniqueness(rep, con)
    timeliness(rep, con)
    representativeness(rep, con)
    informativeness(rep, con)
    rep.save(args.out)


if __name__ == "__main__":
    main()
