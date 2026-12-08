"""Stage 2: origins of the deviations found in Stage 1 (mechanisms M1 to M4)."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, kruskal, mannwhitneyu, rankdata, spearmanr

from hmp_common import (CENTRES, LOW_DEPTH, VAGINAL_SITES, Report, bray_curtis, chi2_test, link, load_meta,
                        load_otu, pct, shannon, visit_pairs)

OUTLIER_QUANTILE = 0.95


def single_centre(frame):
    """Rows whose run-centre label names exactly one of the four centres."""
    return frame[frame["RUNCENTER"].isin(CENTRES)]


def kruskal_by(values, groups):
    return kruskal(*[v.to_numpy() for _, v in values.groupby(groups)]).pvalue


def centre_and_depth(rep, meta, linked, depth, diversity):
    rep.h2("M1: sequencing centre, body site and read depth")
    table = pd.crosstab(single_centre(meta)["HMPbodysubsite"], single_centre(meta)["RUNCENTER"])
    p, v = chi2_test(table)
    rep.text("Samples by body site and centre (single-centre labels):")
    rep.table(table)
    rep.stat("Body site x centre", f"chi-squared p = {p:.2g}, Cramér's V = {v:.3f}")

    rep.text("Read depth by run-centre label:")
    rep.table(depth.groupby(linked["RUNCENTER"]).agg(["count", "mean", "median"]).round(0))
    single = single_centre(linked)
    rep.stat("Depth across the four centres", f"Kruskal-Wallis p = {kruskal_by(depth[single.index], single['RUNCENTER']):.2g}")

    residual = diversity - diversity.groupby(linked["HMPbodysubsite"]).transform("mean")
    rep.text("Shannon diversity relative to the body-site mean, by centre:")
    rep.table(residual[single.index].groupby(single["RUNCENTER"]).agg(["count", "mean", "median"]).round(3))
    rep.stat("Site-centred Shannon diversity across the four centres",
             f"Kruskal-Wallis p = {kruskal_by(residual[single.index], single['RUNCENTER']):.2g}")


def rate_table(frame, by):
    table = frame.groupby(by)["returned"].agg(returned="sum", subjects="count")
    table["% returned"] = (100 * table["returned"] / table["subjects"]).round(1)
    return table


def visit2_dropout(rep, linked, diversity):
    rep.h2("M2: dropout between visits")
    v1, v2 = linked[linked["visit"] == "1"], linked[linked["visit"] == "2"]

    both = v1.merge(v2[["RSID", "HMPbodysubsite"]].drop_duplicates(), on=["RSID", "HMPbodysubsite"])
    by_site = pd.DataFrame({"visit 1": v1.groupby("HMPbodysubsite")["RSID"].nunique(),
                            "both visits": both.groupby("HMPbodysubsite")["RSID"].nunique()}).fillna(0).astype(int)
    by_site["% completed"] = (100 * by_site["both visits"] / by_site["visit 1"]).round(1)
    p, v = chi2_test(np.array([by_site["both visits"], by_site["visit 1"] - by_site["both visits"]]))
    rep.text("Subjects sampled at visit 1 and again at visit 2, by body site:")
    rep.table(by_site.sort_values("% completed"))
    rep.stat("Completion x body site", f"chi-squared p = {p:.2g}, Cramér's V = {v:.3f}")

    subjects = linked.groupby("RSID").agg(sex=("sex", "first"))
    subjects["returned"] = subjects.index.isin(v2["RSID"])
    subjects["returned at shared sites"] = subjects.index.isin(v2.loc[~v2["HMPbodysubsite"].isin(VAGINAL_SITES), "RSID"])
    subjects["centre"] = v1.groupby("RSID")["centre"].agg(lambda c: c.mode().iloc[0])
    rep.stat("Subjects with a visit-2 sample", pct(int(subjects["returned"].sum()), len(subjects)))

    rep.text("Return rate by sex:")
    rep.table(rate_table(subjects, "sex"))
    for column in ["returned", "returned at shared sites"]:
        p = fisher_exact(pd.crosstab(subjects["sex"], subjects[column]))[1]
        rep.stat(f"Sex x `{column}`", f"Fisher exact p = {p:.2g}")
    rep.text("Return rate by centre of the visit-1 samples:")
    enrolled = subjects[subjects["centre"].isin(CENTRES)]
    rep.table(rate_table(enrolled, "centre"))
    p, v = chi2_test(pd.crosstab(enrolled["centre"], enrolled["returned"]))
    rep.stat("Centre x return", f"chi-squared p = {p:.2g}, Cramér's V = {v:.3f}")
    rep.text("Return rate by sex within centre:")
    rep.table(rate_table(enrolled, ["centre", "sex"]).reset_index(), index=False)

    baseline = diversity[v1.index]
    standardised = baseline.groupby(v1["HMPbodysubsite"]).transform(lambda x: (x - x.mean()) / x.std(ddof=0))
    for label, values in [("Visit-1 Shannon diversity", baseline), ("Visit-1 Shannon diversity, z-scored within body site", standardised)]:
        per_subject = values.groupby(v1["RSID"]).mean()
        back = subjects["returned"].reindex(per_subject.index).to_numpy()
        a, b = per_subject[back], per_subject[~back]
        rep.stat(f"{label}, returners vs non-returners",
                 f"{a.mean():.2f} vs {b.mean():.2f}, Mann-Whitney p = {mannwhitneyu(a, b).pvalue:.2g}")


def community_outliers(rep, counts, linked, depth):
    rep.h2("M3: community outliers by centre")
    rank = pd.Series(np.nan, index=linked.index)
    sequenced = linked[depth > 0]
    for _, samples in sequenced.groupby("HMPbodysubsite").groups.items():
        profiles = (counts[samples] / depth[samples]).to_numpy().T
        distance = np.abs(profiles - profiles.mean(axis=0)).sum(axis=1) / 2
        rank[samples] = rankdata(distance, method="max") / len(distance)
    outlier = rank >= OUTLIER_QUANTILE
    rep.text(f"A sample is an outlier if its Bray-Curtis distance to the mean profile of its body site is in the "
             f"top {100 * (1 - OUTLIER_QUANTILE):.0f}% for that site.")
    rep.stat("Outliers", pct(int(outlier.sum()), len(sequenced)))
    rep.stat(f"Outliers with at least {LOW_DEPTH:,} reads", pct(int((outlier & (depth >= LOW_DEPTH)).sum()), int(outlier.sum())))

    single = single_centre(linked)
    table = pd.DataFrame({"samples": single.groupby("RUNCENTER").size(),
                          "outliers": outlier[single.index].groupby(single["RUNCENTER"]).sum(),
                          f"outliers >= {LOW_DEPTH:,} reads":
                              (outlier & (depth >= LOW_DEPTH))[single.index].groupby(single["RUNCENTER"]).sum()})
    table["expected"] = ((1 - OUTLIER_QUANTILE) * single[depth[single.index] > 0].groupby("RUNCENTER").size()).round(1)
    table["observed / expected"] = (table["outliers"] / table["expected"]).round(2)
    table["median distance percentile"] = (100 * rank[single.index].groupby(single["RUNCENTER"]).median()).round(1)
    rep.table(table)
    p, v = chi2_test(np.array([table["outliers"], table["samples"] - table["outliers"]]))
    rep.stat("Outlier x centre", f"chi-squared p = {p:.2g}, Cramér's V = {v:.3f}")
    ranked = rank[single.index].dropna()
    rep.stat("Distance percentile across centres (no cut-off)",
             f"Kruskal-Wallis p = {kruskal_by(ranked, single.loc[ranked.index, 'RUNCENTER']):.2g}")


def visits_at_different_centres(frame):
    """Subjects whose visit-1 and visit-2 samples carry different sets of run-centre labels."""
    labels = frame[frame["visit"].isin(["1", "2"])].groupby(["RSID", "visit"])["RUNCENTER"].agg(lambda c: frozenset(c.dropna()))
    wide = labels.unstack("visit").dropna()
    return set(wide.index[(wide["1"] != wide["2"]) & (wide["1"].map(len) > 0) & (wide["2"].map(len) > 0)])


def centre_and_visit(rep, counts, meta, linked, depth):
    rep.h2("M4: sequencing centre and visit")
    single = single_centre(meta)
    table = pd.crosstab(single["RUNCENTER"], single["visitno"])
    p, v = chi2_test(table)
    table["% visit 2"] = (100 * single["visit"].eq("2").groupby(single["RUNCENTER"]).mean()).round(1)
    rep.table(table)
    rep.stat("Centre x visit", f"chi-squared p = {p:.2g}, Cramér's V = {v:.3f}")

    subjects = meta["RSID"].nunique()
    rep.stat("Subjects with samples under more than one run-centre label",
             pct(int((meta.groupby("RSID")["RUNCENTER"].nunique() > 1).sum()), subjects))
    rep.stat("Subjects with visit 1 and visit 2 at different centres", pct(len(visits_at_different_centres(meta)), subjects))

    switched = visits_at_different_centres(linked.reset_index())
    pairs = visit_pairs(linked, depth)
    pairs = pairs[pairs["min_depth"] > 0].copy()
    pairs["bc"] = [bray_curtis(counts[a], counts[b]) for a, b in zip(pairs["s1"], pairs["s2"])]
    different = pairs["subject"].isin(switched)
    a, b = pairs.loc[different, "bc"], pairs.loc[~different, "bc"]
    rep.text("Bray-Curtis dissimilarity between visit 1 and visit 2 of the same subject and body site:")
    rep.table(pd.DataFrame({"pairs": [len(a), len(b)], "mean": [a.mean(), b.mean()], "median": [a.median(), b.median()]},
                           index=["different centres", "same centre"]).round(3))
    rep.stat("Different vs same centre", f"one-sided Mann-Whitney p = {mannwhitneyu(a, b, alternative='greater').pvalue:.2g}")
    gap = (pairs.loc[different, "d1"] - pairs.loc[different, "d2"]).abs()
    rho, p = spearmanr(gap, a)
    rep.stat("Depth difference vs dissimilarity, different centres", f"Spearman rho = {rho:.2f}, p = {p:.2g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--otu", required=True, help="otu_table_psn_v35.txt")
    ap.add_argument("--meta", required=True, help="v35_map_uniquebyPSN.txt")
    ap.add_argument("--out", default="reports/stage2_origins.md")
    args = ap.parse_args()

    counts, _ = load_otu(args.otu)
    meta = load_meta(args.meta)
    counts, linked, depth = link(counts, meta)
    diversity = shannon(counts)

    rep = Report()
    rep.h1("Stage 2: origins of the deviations in the HMP HMQCP v35 release")
    centre_and_depth(rep, meta, linked, depth, diversity)
    visit2_dropout(rep, linked, diversity)
    community_outliers(rep, counts, linked, depth)
    centre_and_visit(rep, counts, meta, linked, depth)
    rep.save(args.out)


if __name__ == "__main__":
    main()
