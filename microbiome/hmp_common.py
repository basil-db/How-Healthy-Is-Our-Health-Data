"""Shared loading and helper functions for the HMP (HMQCP v35) analyses."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

BODY_SITES = [
    "Anterior_nares", "Attached_Keratinized_gingiva", "Buccal_mucosa", "Hard_palate",
    "Left_Antecubital_fossa", "Left_Retroauricular_crease", "Mid_vagina", "Palatine_Tonsils",
    "Posterior_fornix", "Right_Antecubital_fossa", "Right_Retroauricular_crease", "Saliva",
    "Stool", "Subgingival_plaque", "Supragingival_plaque", "Throat", "Tongue_dorsum",
    "Vaginal_introitus",
]
VAGINAL_SITES = ["Mid_vagina", "Posterior_fornix", "Vaginal_introitus"]
CENTRES = ["BCM", "BI", "JCVI", "WUGC"]
TAXONOMY_COLUMNS = ("Consensus Lineage", "taxonomy")
LOW_DEPTH = 1000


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

    def table(self, df, index=True):
        self.parts.append((df.to_markdown(index=index) if len(df) else "_(empty)_") + "\n")

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.parts))
        print(f"Report written to {path}")


def pct(num, denom):
    return "n/a" if denom == 0 else f"{num:,} of {denom:,} ({100 * num / denom:.1f}%)"


def read_otu(path):
    """OTU table as read from disk (OTU x sample) and the taxonomy string of every OTU."""
    with open(path) as f:
        skip = 0
        for line in f:
            if line.startswith("#OTU") or not line.startswith("#"):
                break
            skip += 1
    raw = pd.read_csv(path, sep="\t", index_col=0, skiprows=skip, low_memory=False)
    raw.columns = raw.columns.astype(str)
    tax_col = next((c for c in TAXONOMY_COLUMNS if c in raw.columns), None)
    taxonomy = raw[tax_col].astype(str) if tax_col else pd.Series(dtype=str)
    return (raw.drop(columns=[tax_col]) if tax_col else raw), taxonomy


def load_otu(path):
    """Read counts (OTU x sample) and taxonomy; non-numeric cells count as zero."""
    raw, taxonomy = read_otu(path)
    return raw.apply(pd.to_numeric, errors="coerce").fillna(0), taxonomy


def load_meta(path):
    """Read the mapping file and add `sample`, `visit` and `centre` (first-listed run centre)."""
    meta = pd.read_csv(path, sep="\t", low_memory=False)
    meta.columns = [c.strip() for c in meta.columns]
    meta["sample"] = meta[meta.columns[0]].astype(str)
    visit = pd.to_numeric(meta["visitno"], errors="coerce").astype("Int64")
    meta["visit"] = visit.astype(str).where(visit.notna()).astype(object)
    centre = meta["RUNCENTER"].where(meta["RUNCENTER"].notna(), "unknown").astype(str)
    meta["centre"] = centre.map(lambda label: label.split(",")[0].strip())
    return meta


def link(counts, meta):
    """Samples present in both files: counts, metadata indexed by sample, and read depth."""
    known = set(meta["sample"])
    shared = [s for s in counts.columns if s in known]
    linked = meta.drop_duplicates("sample").set_index("sample").loc[shared]
    counts = counts[shared]
    return counts, linked, counts.sum(axis=0)


def shannon(counts):
    """Shannon diversity (natural log) of every sample."""
    out = {}
    for sample in counts.columns:
        x = counts[sample].to_numpy(dtype=float)
        x = x[x > 0]
        p = x / x.sum() if x.size else x
        out[sample] = float(-(p * np.log(p)).sum())
    return pd.Series(out)


def bray_curtis(a, b):
    """Bray-Curtis dissimilarity between the relative abundances of two count vectors."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.abs(a / a.sum() - b / b.sum()).sum() / 2)


def rank_biserial(a, b):
    """Rank-biserial correlation; positive when values in `a` tend to exceed those in `b`."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = a[:, None] - b[None, :]
    return float(((diff > 0).sum() - (diff < 0).sum()) / diff.size)


def chi2_test(table):
    """Chi-squared test of independence: p-value and Cramér's V."""
    chi2, p = chi2_contingency(table)[:2]
    v = np.sqrt(chi2 / (np.asarray(table).sum() * (min(table.shape) - 1)))
    return float(p), float(v)


def visit_pairs(linked, depth):
    """One row per subject and body site sequenced at visit 1 and at visit 2."""
    m = linked[linked["visit"].isin(["1", "2"]) & linked["HMPbodysubsite"].notna()].reset_index()
    m = m.drop_duplicates(["RSID", "HMPbodysubsite", "visit"])
    keys = ["RSID", "HMPbodysubsite"]
    cols = keys + ["sample", "centre"]
    pairs = m.loc[m["visit"] == "1", cols].merge(m.loc[m["visit"] == "2", cols], on=keys, suffixes=("1", "2"))
    pairs = pairs.rename(columns={"RSID": "subject", "HMPbodysubsite": "site", "sample1": "s1",
                                  "sample2": "s2", "centre1": "c1", "centre2": "c2"})
    pairs["d1"], pairs["d2"] = depth[pairs["s1"]].to_numpy(), depth[pairs["s2"]].to_numpy()
    pairs["min_depth"] = pairs[["d1", "d2"]].min(axis=1)
    pairs["switcher"] = pairs["c1"] != pairs["c2"]
    return pairs.sort_values(["subject", "site"]).reset_index(drop=True)
