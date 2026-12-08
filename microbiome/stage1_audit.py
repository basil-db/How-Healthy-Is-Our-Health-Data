"""Stage 1: data quality audit of the HMP HMQCP v35 OTU table and mapping file."""

from __future__ import annotations

import argparse
import hashlib

import pandas as pd
from scipy.stats import kruskal, mannwhitneyu

from hmp_common import BODY_SITES, LOW_DEPTH, Report, link, load_meta, pct, read_otu

REQUIRED_COLUMNS = ["#SampleID", "RSID", "visitno", "sex", "HMPbodysubsite", "RUNCENTER"]
SAMPLE_ID = r"\d{9}"
QUALITY_FLAGS = ["Mislabeled", "Contaminated"]
RANKS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]

# Phylum names in the table and their current valid names (Oren and Garrity 2021).
RENAMED_PHYLA = {
    "p__Firmicutes": "Bacillota",
    "p__Bacteroidetes": "Bacteroidota",
    "p__Proteobacteria": "Pseudomonadota",
    "p__Actinobacteria": "Actinomycetota",
    "p__Fusobacteria": "Fusobacteriota",
    "p__Tenericutes": "Mycoplasmatota",
}


def conformance(rep, raw, counts, taxonomy, meta):
    rep.h2("Conformance")
    rep.stat("Required metadata columns missing", [c for c in REQUIRED_COLUMNS if c not in meta.columns] or "none")
    rep.stat("OTU-table sample IDs not 9-digit numeric",
             pct(int((~raw.columns.to_series().str.fullmatch(SAMPLE_ID)).sum()), raw.shape[1]))
    rep.stat("Metadata sample IDs not 9-digit numeric",
             pct(int((~meta["sample"].str.fullmatch(SAMPLE_ID)).sum()), len(meta)))

    cells = counts.size
    rep.stat("Non-numeric count cells", pct(int(counts.isna().sum().sum() - raw.isna().sum().sum()), cells))
    rep.stat("Negative count cells", pct(int((counts < 0).sum().sum()), cells))
    rep.stat("Non-integer count cells", pct(int((counts.fillna(0) % 1 != 0).sum().sum()), cells))

    rep.stat("Body-site labels outside the 18 HMP sites",
             sorted(set(meta["HMPbodysubsite"].dropna()) - set(BODY_SITES)) or "none")
    rep.table(meta["visitno"].value_counts(dropna=False).rename("samples").rename_axis("visitno").to_frame())
    rep.table(meta["sex"].value_counts(dropna=False).rename("samples").rename_axis("sex").to_frame())

    if taxonomy.empty:
        return
    ranks = taxonomy.str.split(";")
    rep.stat("Taxonomy strings not starting with `k__`", pct(int((~taxonomy.str.startswith("k__")).sum()), len(taxonomy)))
    deepest = ranks.map(lambda parts: sum(len(p.strip()) > 3 for p in parts))
    depth = deepest.value_counts().sort_index().rename("OTUs").to_frame()
    depth.index = [RANKS[d - 1] if 0 < d <= len(RANKS) else "unclassified" for d in depth.index]
    rep.text("Deepest assigned rank per OTU:")
    rep.table(depth)

    phylum = ranks.map(lambda parts: parts[1].strip() if len(parts) > 1 else "unassigned")
    renamed = phylum.value_counts().reindex(list(RENAMED_PHYLA)).fillna(0).astype(int).rename("OTUs").to_frame()
    renamed.index.name = "phylum"
    renamed["current name"] = pd.Series(RENAMED_PHYLA)
    renamed["% of OTUs"] = (100 * renamed["OTUs"] / len(taxonomy)).round(1)
    rep.text("OTUs assigned to phyla that have since been renamed:")
    rep.table(renamed)
    rep.stat("OTUs in renamed phyla", pct(int(renamed["OTUs"].sum()), len(taxonomy)))


def completeness(rep, counts, meta, depth_all):
    rep.h2("Completeness")
    in_otu, in_meta = set(counts.columns), set(meta["sample"])
    otu_only, meta_only = sorted(in_otu - in_meta), sorted(in_meta - in_otu)
    rep.stat("Samples in OTU table", f"{len(in_otu):,}")
    rep.stat("Samples in metadata", f"{len(in_meta):,}")
    rep.stat("Linked samples", f"{len(in_otu & in_meta):,}")
    rep.stat("Sequence data without metadata", f"{len(otu_only):,}")
    rep.stat("Metadata without sequence data", f"{len(meta_only):,}")
    if otu_only:
        linked_ids = pd.to_numeric(pd.Series(sorted(in_otu & in_meta)), errors="coerce")
        ids = pd.to_numeric(pd.Series(otu_only), errors="coerce")
        rep.stat("ID range, linked samples", f"{linked_ids.min():.0f} to {linked_ids.max():.0f}")
        rep.stat("ID range, sequence data without metadata", f"{ids.min():.0f} to {ids.max():.0f}")
        rep.stat("Median read depth, sequence data without metadata", f"{depth_all[otu_only].median():,.0f}")
    if meta_only:
        unlinked = meta[meta["sample"].isin(meta_only)]
        rep.text("Metadata without sequence data, by visit:")
        rep.table(unlinked["visitno"].value_counts().rename("samples").rename_axis("visitno").to_frame())

    missing = meta.drop(columns=["sample", "visit", "centre"]).isna().sum()
    rep.text("Metadata columns with missing values:")
    rep.table(pd.DataFrame({"missing": missing, "%": (100 * missing / len(meta)).round(1)})[missing > 0])

    rep.stat("Subjects", f"{meta['RSID'].nunique():,}")
    visits = meta.groupby("RSID")["visitno"].nunique()
    rep.text("Number of visits per subject:")
    rep.table(visits.value_counts().sort_index().rename("subjects").rename_axis("visits").to_frame())
    rep.stat("Subjects with exactly two visits", pct(int((visits == 2).sum()), len(visits)))

    sites = meta.groupby("RSID")["HMPbodysubsite"].nunique()
    rep.stat("Subjects with all 18 body sites", pct(int((sites == len(BODY_SITES)).sum()), len(sites)))
    rep.stat("Median body sites per subject", f"{sites.median():.0f}")
    sex = meta.groupby("RSID")["sex"].first()
    rep.text("Body sites per subject, by sex:")
    rep.table(sites.groupby(sex).describe()[["count", "min", "50%", "max"]])

    rep.stat(f"Samples with fewer than {LOW_DEPTH:,} reads", pct(int((depth_all < LOW_DEPTH).sum()), len(depth_all)))
    rep.stat("Samples with zero reads", pct(int((depth_all == 0).sum()), len(depth_all)))
    rep.text("Read depth per sample:")
    rep.table(depth_all.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(0).rename("reads").to_frame())
    zeros = 100 * (counts == 0).mean(axis=0)
    rep.stat("Zero entries per sample", f"mean {zeros.mean():.1f}%, median {zeros.median():.1f}%")


def uniqueness(rep, counts, meta):
    rep.h2("Uniqueness")
    rep.stat("Duplicate sample IDs in OTU table", int(counts.columns.duplicated().sum()))
    rep.stat("Duplicate sample IDs in metadata", int(meta["sample"].duplicated().sum()))
    rep.stat("Duplicate metadata rows", int(meta.duplicated().sum()))
    digest = pd.Series({s: hashlib.sha1(counts[s].to_numpy().tobytes()).hexdigest() for s in counts.columns})
    identical = digest[digest.duplicated(keep=False)]
    rep.stat("Samples sharing an identical count vector", f"{len(identical)} in {identical.nunique()} groups")
    if len(identical):
        info = meta.drop_duplicates("sample").set_index("sample").reindex(identical.index)
        table = info[["RSID", "visitno", "HMPbodysubsite", "RUNCENTER"]].assign(
            group=pd.factorize(identical)[0] + 1, reads=counts[identical.index].sum(axis=0).to_numpy())
        rep.table(table.sort_values("group"))


def quality_flags(rep, linked, depth):
    rep.h2("Quality flags")
    for flag in [f for f in QUALITY_FLAGS if f in linked.columns]:
        missing = linked[flag].isna()
        rep.stat(f"`{flag}` missing", pct(int(missing.sum()), len(linked)))
        rep.stat(f"`{flag}` values where present", linked[flag].dropna().value_counts().to_dict())
        if missing.any() and not missing.all():
            a, b = depth[missing.to_numpy()], depth[~missing.to_numpy()]
            rep.stat(f"Mean read depth, `{flag}` missing vs present",
                     f"{a.mean():,.0f} vs {b.mean():,.0f} ({100 * (a.mean() / b.mean() - 1):+.0f}%), "
                     f"Mann-Whitney p = {mannwhitneyu(a, b).pvalue:.2g}")
    constant = [c for c in linked.columns if linked[c].nunique(dropna=True) == 1]
    rep.stat("Metadata columns with a single value", constant or "none")


def depth_by_site(rep, linked, depth):
    rep.h2("Read depth by body site")
    groups = depth.groupby(linked["HMPbodysubsite"])
    table = groups.agg(["count", "median"]).round(0)
    table[f"% below {LOW_DEPTH:,}"] = (100 * groups.apply(lambda d: (d < LOW_DEPTH).mean())).round(1)
    rep.table(table.sort_values("median"))
    rep.stat("Kruskal-Wallis p", f"{kruskal(*[g.to_numpy() for _, g in groups]).pvalue:.2g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--otu", required=True, help="otu_table_psn_v35.txt")
    ap.add_argument("--meta", required=True, help="v35_map_uniquebyPSN.txt")
    ap.add_argument("--out", default="reports/stage1_audit.md")
    args = ap.parse_args()

    raw, taxonomy = read_otu(args.otu)
    counts = raw.apply(pd.to_numeric, errors="coerce")
    meta = load_meta(args.meta)

    rep = Report()
    rep.h1("Stage 1: audit of the HMP HMQCP v35 release")
    conformance(rep, raw, counts, taxonomy, meta)
    counts = counts.fillna(0)
    completeness(rep, counts, meta, counts.sum(axis=0))
    uniqueness(rep, counts, meta)
    linked_counts, linked, depth = link(counts, meta)
    quality_flags(rep, linked, depth)
    depth_by_site(rep, linked, depth)
    rep.save(args.out)


if __name__ == "__main__":
    main()
