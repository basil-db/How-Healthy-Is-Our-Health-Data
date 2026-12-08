"""Stage 2: origin of the annotation inconsistencies in CARMEN-I (T2)."""

from __future__ import annotations

import argparse
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd

from text_common import (REPORT_TYPES, TOKEN, Report, annotation_table, load_annotations, load_mappings, load_texts,
                         pct, wilson_interval)

MIN_OCCURRENCES = 8
CONTEXT_WINDOW = 6
SIMILAR_CONTEXT = 0.30

MIN_DISCOVERY_MENTIONS = 5
LABEL_PURITY = 0.95
MIN_STRING_LENGTH = 5

WORD = re.compile(r"\w+")


def label_context(rep, texts, annotations):
    """Words around the mentions of strings with several labels, compared between the labels."""
    rep.h2("T2: context of strings annotated with more than one label")
    ner = annotation_table(annotations)
    labels = ner.groupby("string")["label"].agg(["nunique", "size"])
    examined = labels.index[(labels["nunique"] > 1) & (labels["size"] >= MIN_OCCURRENCES)]

    context = defaultdict(lambda: defaultdict(set))
    for row in ner[ner["string"].isin(examined)].itertuples():
        text = texts.get(row.file)
        if not text:
            continue
        before = WORD.findall(text[:row.start].lower())[-CONTEXT_WINDOW:]
        after = WORD.findall(text[row.end:].lower())[:CONTEXT_WINDOW]
        context[row.string][row.label].update(before + after)

    rows = []
    for string in examined:
        words = [w for w in context[string].values() if w]
        if len(words) < 2:
            continue
        overlap = max(len(a & b) / len(a | b) for a, b in combinations(words, 2))
        counts = ner.loc[ner["string"] == string, "label"].value_counts()
        rows.append({"string": string, "labels": ", ".join(f"{label} {n}" for label, n in counts.items()),
                     "context overlap": round(overlap, 3), "similar contexts": overlap > SIMILAR_CONTEXT})
    table = pd.DataFrame(rows, columns=["string", "labels", "context overlap", "similar contexts"])
    rep.text(f"Strings with more than one label and at least {MIN_OCCURRENCES} mentions. The context of a label is "
             f"the set of words within {CONTEXT_WINDOW} words of its mentions; the overlap is the largest Jaccard "
             f"index between two labels of the string. Contexts count as similar above {SIMILAR_CONTEXT}.")
    rep.stat("Strings examined", f"{len(table):,}")
    rep.stat("Labels occur in different contexts", f"{int((~table['similar contexts']).sum()):,}")
    rep.stat("Labels occur in similar contexts", f"{int(table['similar contexts'].sum()):,}")
    rep.table(table.sort_values("context overlap", ascending=False))


def tokens(text):
    return [(unicodedata.normalize("NFKC", m.group()).casefold(), m.start(), m.end()) for m in TOKEN.finditer(text)]


def key(string):
    return tuple(token for token, _, _ in tokens(string))


def usable(string):
    string = unicodedata.normalize("NFKC", string).strip()
    words = [token for token in key(string) if any(c.isalnum() for c in token)]
    return (len(string) >= MIN_STRING_LENGTH and any(c.isalpha() for c in string) and bool(words)
            and not (len(words) == 1 and len(words[0]) < MIN_STRING_LENGTH))


def fold(report):
    return int.from_bytes(hashlib.sha256(report.encode("utf-8")).digest()[:8], "big") % 2


def consistent_strings(files, mentions, corpus_counts, spelling):
    """Strings with a consistent label in `files` and in the whole corpus."""
    counts = defaultdict(Counter)
    for stem in files:
        for a in mentions.get(stem, []):
            if not a["discontinuous"] and key(a["text"]):
                counts[key(a["text"])][a["label"]] += 1
    lexicon = {}
    for k, by_label in counts.items():
        label, n = by_label.most_common(1)[0]
        total = sum(by_label.values())
        top, top_n = corpus_counts[k].most_common(1)[0]
        if (total >= MIN_DISCOVERY_MENTIONS and n / total >= LABEL_PURITY and top == label
                and top_n / sum(corpus_counts[k].values()) >= LABEL_PURITY and usable(spelling[k])):
            lexicon[k] = label
    return lexicon


def occurrences(text, lexicon):
    """Longest non-overlapping occurrences of lexicon strings in a text."""
    toks = tokens(text)
    words = [t[0] for t in toks]
    by_first = defaultdict(list)
    for k in lexicon:
        by_first[k[0]].append(k)
    found = [(toks[i][1], toks[i + len(k) - 1][2], k)
             for i, word in enumerate(words) for k in by_first.get(word, []) if tuple(words[i:i + len(k)]) == k]
    kept = []
    for start, end, k in sorted(found, key=lambda m: (m[0] - m[1], m[0], m[1], m[2])):
        if not any(s < end and start < e for s, e, _ in kept):
            kept.append((start, end, k))
    return kept


def unannotated_occurrences(rep, mp, texts, annotations, out_csv):
    """Strings labelled consistently in one half of the reports, searched for in the other half."""
    rep.h2("T2: unannotated occurrences of consistently labelled strings")
    docs = mp[mp["annotated"] & mp["filename"].isin(texts) & mp["filename"].isin(annotations)].copy()
    docs["fold"] = docs["report"].map(fold)

    mentions, corpus_counts, spelling = {}, defaultdict(Counter), {}
    for stem in docs["filename"]:
        text = texts[stem]
        mentions[stem] = []
        for a in annotations[stem]:
            inside = 0 <= a["start"] < a["end"] <= len(text)
            if a["discontinuous"]:
                if inside:
                    mentions[stem].append(a)
            elif inside and text[a["start"]:a["end"]] == a["text"]:
                mentions[stem].append(a)
                if key(a["text"]):
                    corpus_counts[key(a["text"])][a["label"]] += 1
                    spelling.setdefault(key(a["text"]), a["text"])

    rows = []
    for held_out in (0, 1):
        lexicon = consistent_strings(docs.loc[docs["fold"] != held_out, "filename"], mentions, corpus_counts, spelling)
        rep.stat(f"Strings searched for in half {held_out + 1}", f"{len(lexicon):,}")
        for doc in docs[docs["fold"] == held_out].itertuples():
            anns = mentions[doc.filename]
            for start, end, k in occurrences(texts[doc.filename], lexicon):
                exact = {a["label"] for a in anns
                         if not a["discontinuous"] and a["start"] == start and a["end"] == end}
                if lexicon[k] in exact:
                    status = "annotated"
                elif exact:
                    status = "other label"
                elif any(a["start"] < end and start < a["end"] for a in anns):
                    status = "overlaps another annotation"
                else:
                    status = "unannotated"
                rows.append({"string": spelling[k], "label": lexicon[k], "status": status,
                             "language": doc.language, "report type": REPORT_TYPES[doc.report_type]})
    found = pd.DataFrame(rows, columns=["string", "label", "status", "language", "report type"])

    def rates(by):
        counts = found.groupby(by + ["status"]).size().unstack(fill_value=0)
        counts = counts.reindex(columns=["annotated", "unannotated", "other label", "overlaps another annotation"],
                                fill_value=0)
        counts.insert(0, "occurrences", counts["annotated"] + counts["unannotated"])
        intervals = [wilson_interval(u, n) if n else (float("nan"),) * 2
                     for u, n in zip(counts["unannotated"], counts["occurrences"])]
        counts["unannotated %"] = (100 * counts["unannotated"] / counts["occurrences"]).round(1)
        counts["95% CI"] = [f"{100 * lo:.1f} to {100 * hi:.1f}" for lo, hi in intervals]
        return counts.rename_axis(columns=None).reset_index()

    rep.text(f"The reports are split in two halves by a hash of the report name (sections of one report stay "
             f"together). A string is searched for in one half if, in the other half, it has at least "
             f"{MIN_DISCOVERY_MENTIONS} mentions of which at least {LABEL_PURITY:.0%} carry one label, the same holds "
             f"in the whole corpus, and it has at least {MIN_STRING_LENGTH} characters. Occurrences are matched as "
             "token sequences, longest first. Occurrences with another label or overlapping another annotation are "
             "counted separately and are not part of the rate.")
    n_unannotated, n_annotated = (found["status"] == "unannotated").sum(), (found["status"] == "annotated").sum()
    rep.stat("Unannotated occurrences", pct(int(n_unannotated), int(n_unannotated + n_annotated)))
    for by in ("label", "report type", "language"):
        rep.table(rates([by]))
    by_string = rates(["string", "label"]).sort_values(["unannotated", "occurrences"], ascending=False)
    rep.text("Strings with the most unannotated occurrences:")
    rep.table(by_string.head(20))
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    by_string.to_csv(out_csv, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--carmen-root", required=True, help="CARMEN-I directory (CARMEN1_mappings.tsv, txt/, ann/)")
    ap.add_argument("--out", default="reports/carmen_stage2_origins.md")
    args = ap.parse_args()

    mp = load_mappings(args.carmen_root)
    texts = load_texts(args.carmen_root, "replaced")
    annotations = load_annotations(args.carmen_root, "replaced", "ner")

    rep = Report()
    rep.h1("CARMEN-I: Stage 2 origin analysis")
    label_context(rep, texts, annotations)
    unannotated_occurrences(rep, mp, texts, annotations, str(Path(args.out).with_suffix("")) + "_strings.csv")
    rep.save(args.out)


if __name__ == "__main__":
    main()
