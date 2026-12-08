"""Stage 1: data quality audit of CARMEN-I."""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu

from text_common import (CARMEN_LAYERS, CARMEN_VERSIONS, NER_LABELS, REPORT_TYPES, SECTIONED_TYPES, TOKEN, Report,
                         annotation_table, load_annotations, load_mappings, load_texts, pct)

MAPPING_COLUMNS = ["filename", "language", "ner_annotations"]
LANGUAGES = {"es", "cat", "bi"}
SECTIONS = {"ANTECEDENTES", "PROCESO_ACTUAL", "EVOL", "EXPLORACION_CLINICA", "EXPLORACION_COMPLEMENTARIA",
            "SEGUIMIENTO", "RADIOGRAFIA", "PLAN_TERAPEUTICO", "INTERVENCION_QUIRURGICA"}
PLACEHOLDER = re.compile(r"\[\*\*([A-Z_]+)\*\*\]")
NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,2})[/\-.](\d{1,2})[/\-.]((?:19|20)\d{2})(?!\d)")
AGE_LABEL = "EDAD_SUJETO_ASISTENCIA"


def normalised(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def conformance(rep, root, mp, texts, annotations):
    rep.h2("Conformance")
    rep.stat("Mapping columns as documented", list(mp.columns[:3]) == MAPPING_COLUMNS)
    rep.stat("Files with a language outside es, cat, bi", int((~mp["language"].isin(LANGUAGES)).sum()))
    rep.stat("Files with ner_annotations outside True, False",
             int((~mp["ner_annotations"].astype(str).isin(["True", "False"])).sum()))
    rep.stat("File names outside the naming scheme", int(mp["report_type"].isna().sum()))
    sectioned = mp[mp["report_type"].isin(SECTIONED_TYPES)]
    rep.stat("Files with an undocumented section name", int((~sectioned["section"].isin(SECTIONS)).sum()))
    for version in CARMEN_VERSIONS:
        rep.stat(f"Text files with invalid UTF-8 or U+FFFD ({version})",
                 sum("�" in text for text in texts[version].values()))
    rep.stat("Replaced-version files that contain a masking placeholder",
             sum(bool(PLACEHOLDER.search(text)) for text in texts["replaced"].values()))

    rows = []
    for (version, layer), by_file in annotations.items():
        outside = differs = total = 0
        for stem, anns in by_file.items():
            text = texts[version].get(stem)
            if text is None:
                continue
            for a in anns:
                total += 1
                if a["start"] < 0 or a["end"] > len(text):
                    outside += 1
                elif not a["discontinuous"] and text[a["start"]:a["end"]] != a["text"]:
                    differs += 1
        rows.append({"version": version, "layer": layer, "annotations": total, "offsets outside the text": outside,
                     "text at offsets differs": differs})
    rep.text("Annotation offsets against the text (discontinuous spans are not compared):")
    rep.table(pd.DataFrame(rows))

    labels = Counter(a["label"] for anns in annotations["replaced", "ner"].values() for a in anns)
    rep.stat("Clinical entity labels outside the documented set",
             {label: n for label, n in labels.items() if label not in NER_LABELS} or "none")

    sums = Path(root) / "SHA256SUMS.txt"
    if sums.exists():
        ok = failed = missing = 0
        for line in sums.read_text(encoding="utf-8").split("\n"):
            parts = line.split(None, 1)
            if len(parts) != 2 or line.startswith("#"):
                continue
            target = Path(root) / parts[1].strip().lstrip("*").removeprefix("./")
            if not target.exists():
                missing += 1
            elif hashlib.sha256(target.read_bytes()).hexdigest() == parts[0].lower():
                ok += 1
            else:
                failed += 1
        rep.stat("SHA-256 checksums", f"{ok:,} match, {failed:,} differ, {missing:,} files not found")


def completeness(rep, mp, texts, annotations):
    rep.h2("Completeness")
    mapped = set(mp["filename"])
    expected = {"anon": mapped, "ner": set(mp.loc[mp["annotated"], "filename"])}
    rows = []
    for version in CARMEN_VERSIONS:
        on_disk = set(texts[version])
        rows.append({"version": version, "files": "text", "expected": len(mapped), "found": len(on_disk),
                     "missing": len(mapped - on_disk), "not in the mapping": len(on_disk - mapped)})
        for layer in CARMEN_LAYERS:
            on_disk = set(annotations[version, layer])
            rows.append({"version": version, "files": f"{layer} annotations", "expected": len(expected[layer]),
                         "found": len(on_disk), "missing": len(expected[layer] - on_disk),
                         "not in the mapping": len(on_disk - expected[layer])})
    rep.table(pd.DataFrame(rows))
    for version in CARMEN_VERSIONS:
        rep.stat(f"Empty or whitespace-only text files ({version})",
                 sum(not text.strip() for text in texts[version].values()))


def consistency(rep, annotations, ner):
    rep.h2("Consistency")
    masked, replaced = annotations["masked", "anon"], annotations["replaced", "anon"]
    shared = sorted(set(masked) & set(replaced))
    rep.stat("Files whose de-identification labels differ between the masked and replaced version",
             pct(sum([a["label"] for a in masked[s]] != [a["label"] for a in replaced[s]] for s in shared),
                 len(shared)))

    relations = Counter()
    for stem, entities in annotations["replaced", "ner"].items():
        for a in replaced.get(stem, []):
            for e in entities:
                if a["end"] <= e["start"] or e["end"] <= a["start"]:
                    continue
                if e["start"] <= a["start"] and a["end"] <= e["end"]:
                    relations["de-identified span inside a clinical entity"] += 1
                elif a["start"] <= e["start"] and e["end"] <= a["end"]:
                    relations["clinical entity inside a de-identified span"] += 1
                else:
                    relations["partial overlap"] += 1
    rep.stat("De-identified spans overlapping clinical entities (replaced version)", dict(relations) or "none")

    ner = ner[ner["string"] != ""]
    labels_per_string = ner.groupby("string")["label"].nunique()
    multi = labels_per_string.index[labels_per_string > 1]
    on_multi = ner[ner["string"].isin(multi)]
    rep.stat("Distinct annotated strings (lower-cased)", f"{len(labels_per_string):,}")
    rep.stat("Strings annotated with more than one label", f"{len(multi):,}")
    rep.stat("Mentions of these strings", pct(len(on_multi), len(ner)))
    rep.stat("Annotated files that contain one", pct(on_multi["file"].nunique(), ner["file"].nunique()))

    pairs = Counter(pair for labels in on_multi.groupby("string")["label"].unique()
                    for pair in combinations(sorted(labels), 2))
    rep.text("Label pairs that share a string:")
    rep.table(pd.DataFrame([{"labels": " / ".join(pair), "strings": n} for pair, n in pairs.most_common()]))
    counts = on_multi.groupby(["string", "label"]).size().unstack(fill_value=0)
    counts.insert(0, "mentions", counts.sum(axis=1))
    rep.text("Most frequent strings with more than one label:")
    rep.table(counts.sort_values("mentions", ascending=False).head(20), index=True)


def plausibility(rep, texts, annotations):
    rep.h2("Plausibility")
    latest = {}
    for stem, text in texts["replaced"].items():
        years = [int(year) for a, b, year in NUMERIC_DATE.findall(text)
                 if 1 <= min(int(a), int(b)) <= 12 and max(int(a), int(b)) <= 31]
        if years:
            latest[stem] = max(years)
    latest = pd.Series(latest, dtype=int)
    rep.stat("Replaced-version files with a numeric date (four-digit year)", pct(len(latest), len(texts["replaced"])))
    rep.text("Files by the latest year among their dates:")
    rep.table(latest.value_counts().sort_index().rename_axis("latest year").rename("files").reset_index())

    ages = pd.Series([int(m.group()) for anns in annotations["replaced", "anon"].values() for a in anns
                      if a["label"] == AGE_LABEL and (m := re.search(r"\d{1,3}", a["text"]))], dtype=float)
    if len(ages):
        rep.stat("Replaced patient ages", f"{len(ages):,} values, minimum {ages.min():.0f}, "
                                          f"median {ages.median():.0f}, maximum {ages.max():.0f}")


def uniqueness(rep, texts):
    rep.h2("Uniqueness")
    for version in CARMEN_VERSIONS:
        groups = Counter(normalised(text) for text in texts[version].values() if text.strip())
        duplicated = [n for n in groups.values() if n > 1]
        rep.stat(f"Files with the same text as another file ({version}; case and whitespace ignored)",
                 f"{sum(duplicated):,} files in {len(duplicated):,} groups")


def subset_table(mp, by):
    table = mp.groupby(by, dropna=False)["annotated"].agg(files="size", annotated="sum").reset_index()
    table["annotated %"] = (100 * table["annotated"] / table["files"]).round(1)
    return table


def representativeness(rep, mp, texts):
    rep.h2("Representativeness")
    mp = mp.copy()
    mp["report type"] = mp["report_type"].map(lambda t: f"{t} ({REPORT_TYPES[t]})" if t in REPORT_TYPES else "other")
    rep.stat("Files with clinical entity annotations", pct(int(mp["annotated"].sum()), len(mp)))
    rep.table(subset_table(mp, "report type"))
    rep.table(subset_table(mp[mp["report_type"].isin(SECTIONED_TYPES)], ["report_type", "section"]))
    rep.table(subset_table(mp, "language"))
    rep.text("Language by report type:")
    rep.table(pd.crosstab(mp["language"], mp["report_type"]), index=True)

    tokens = mp["filename"].map(lambda stem: len(TOKEN.findall(texts["replaced"][stem]))
                                if stem in texts["replaced"] else None)
    selected, rest = tokens[mp["annotated"]].dropna(), tokens[~mp["annotated"]].dropna()
    if len(selected) and len(rest):
        u, p = mannwhitneyu(selected, rest, alternative="two-sided")
        rep.stat("Median tokens per file", f"{selected.median():.0f} annotated, {rest.median():.0f} not annotated "
                                           f"(Mann-Whitney p = {p:.2e}, rank-biserial r = "
                                           f"{2 * u / (len(selected) * len(rest)) - 1:.2f})")


def informativeness(rep, texts, annotations, ner):
    rep.h2("Informativeness")
    table = ner.groupby("label").agg(mentions=("label", "size"), files=("file", "nunique"))
    table["mentions %"] = (100 * table["mentions"] / len(ner)).round(1)
    rep.table(table.sort_values("mentions", ascending=False), index=True)

    same = different = 0
    for anns in annotations["replaced", "ner"].values():
        anns = sorted(anns, key=lambda a: (a["start"], -a["end"]))
        for i, outer in enumerate(anns):
            for inner in anns[i + 1:]:
                if inner["start"] >= outer["end"]:
                    break
                if inner["end"] <= outer["end"]:
                    same += inner["label"] == outer["label"]
                    different += inner["label"] != outer["label"]
    rep.stat("Entities nested in an entity of the same label", f"{same:,}")
    rep.stat("Entities nested in an entity of another label", f"{different:,}")

    placeholders = pd.Series({stem: len(PLACEHOLDER.findall(text)) for stem, text in texts["masked"].items()})
    rep.stat("Masking placeholders (masked version)",
             f"{placeholders.sum():,} in total, median {placeholders.median():.0f} and at most "
             f"{placeholders.max():,} per file")
    rep.stat("Masked files without a placeholder", pct(int((placeholders == 0).sum()), len(placeholders)))
    by_label = Counter(label for text in texts["masked"].values() for label in PLACEHOLDER.findall(text))
    rep.table(pd.DataFrame(by_label.most_common(), columns=["placeholder", "count"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--carmen-root", required=True, help="CARMEN-I directory (CARMEN1_mappings.tsv, txt/, ann/)")
    ap.add_argument("--out", default="reports/carmen_stage1_audit.md")
    args = ap.parse_args()

    mp = load_mappings(args.carmen_root)
    texts = {version: load_texts(args.carmen_root, version) for version in CARMEN_VERSIONS}
    annotations = {(version, layer): load_annotations(args.carmen_root, version, layer)
                   for version in CARMEN_VERSIONS for layer in CARMEN_LAYERS}
    ner = annotation_table(annotations["replaced", "ner"])

    rep = Report()
    rep.h1("CARMEN-I: Stage 1 audit")
    rep.stat("Files in the mapping", f"{len(mp):,}")
    conformance(rep, args.carmen_root, mp, texts, annotations)
    completeness(rep, mp, texts, annotations)
    consistency(rep, annotations, ner)
    plausibility(rep, texts, annotations)
    uniqueness(rep, texts)
    representativeness(rep, mp, texts)
    informativeness(rep, texts, annotations, ner)
    rep.save(args.out)


if __name__ == "__main__":
    main()
