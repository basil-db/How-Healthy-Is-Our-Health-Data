"""Stage 3: effect of a minimum read depth on cohort composition and on longitudinal change."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from hmp_common import Report, bray_curtis, link, load_meta, load_otu, pct, rank_biserial, visit_pairs

THRESHOLDS = [1000, 2000, 3000, 5000, 7500, 10000]
MIN_SITE_SAMPLES = 20
MIN_SITE_SUBJECTS = 15
MIN_SITES = 3
MIN_SUBJECTS = 20
TREND_MIN_SUBJECTS = 60


def permutation_p(null, observed, two_sided=False):
    null = np.asarray(null, dtype=float)
    if two_sided:
        centre = np.median(null)
        return float(((np.abs(null - centre) >= abs(observed - centre)).sum() + 1) / (len(null) + 1))
    return float(((null >= observed).sum() + 1) / (len(null) + 1))


def fmt(table):
    """Round a results table; p-values to two significant digits."""
    p_columns = [c for c in table.columns if c == "p" or c.startswith("p (")]
    p_values = table[p_columns].map(lambda p: f"{p:.2g}" if pd.notna(p) else "")
    return table.round(3).assign(**p_values)


def cohort_composition(rep, linked, depth, thresholds, n_perm, rng):
    """Centre and body-site composition of one sample per subject and body site."""
    rep.h2("Centre and body-site composition")
    cohort = linked.sort_values("visit", kind="stable").drop_duplicates(["RSID", "HMPbodysubsite"])
    cohort = cohort[cohort["HMPbodysubsite"].notna()]
    d = depth[cohort.index].to_numpy()
    codes, centres = pd.factorize(cohort["centre"], sort=True)
    n = len(cohort)
    rep.stat("Samples (one per subject and body site, first visit available)", f"{n:,}")

    def shares(keep):
        return np.bincount(codes[keep], minlength=len(centres)) / len(keep)

    baseline = shares(np.arange(n))
    rows = []
    for t in thresholds:
        keep = np.flatnonzero(d >= t)
        if len(keep) == 0:
            continue
        shift = np.abs(shares(keep) - baseline).max()
        null = [np.abs(shares(rng.permutation(n)[:len(keep)]) - baseline).max() for _ in range(n_perm)]
        row = {"threshold": t, "samples": len(keep), "% retained": 100 * len(keep) / n}
        row.update({f"{c} % retained": 100 * (d[codes == i] >= t).mean() for i, c in enumerate(centres)})
        row.update({"largest change in centre share": shift, "random removal (median)": np.median(null),
                    "p": permutation_p(null, shift)})
        rows.append(row)
    rep.text("Retention by centre, and the largest change in any centre's share of the cohort compared with "
             "removing the same number of samples at random:")
    rep.table(fmt(pd.DataFrame(rows).set_index("threshold")))

    site = cohort["HMPbodysubsite"].to_numpy()
    retained = pd.DataFrame({t: pd.Series(site[d >= t]).value_counts() for t in [0] + thresholds}).fillna(0).astype(int)
    rep.text("Samples retained per body site:")
    rep.table(retained.rename(columns={0: "all"}).sort_index())
    eligible = retained.index[retained[0] >= MIN_SITE_SAMPLES]
    rep.text(f"Body sites with at least {MIN_SITE_SAMPLES} samples:")
    rep.table(pd.DataFrame({"sites": [f"{int((retained.loc[eligible, t] >= MIN_SITE_SAMPLES).sum())} of {len(eligible)}"
                                      for t in thresholds]}, index=pd.Index(thresholds, name="threshold")))


def paired_cohort(rep, pairs, site, thresholds, n_perm, rng):
    """Paired subjects of one body site: who remains when both samples must pass the threshold."""
    rep.h2(f"Paired cohort: {site}")
    pairs = pairs[pairs["site"] == site].reset_index(drop=True)
    switcher = pairs["switcher"].to_numpy()
    rep.stat("Subjects with both visits", len(pairs))
    rep.stat("Visits sequenced at different centres", pct(int(switcher.sum()), len(pairs)))
    rep.text("Centre at visit 1 (rows) and visit 2 (columns):")
    rep.table(pd.crosstab(pairs["c1"], pairs["c2"]))

    depth = np.concatenate([pairs["d1"], pairs["d2"]])
    first, second = np.arange(len(pairs)), np.arange(len(pairs)) + len(pairs)
    base = switcher.mean()
    rows = []
    for t in thresholds:
        keep = depth >= t
        passed = keep[first] & keep[second]
        if not passed.any():
            continue
        null = []
        for _ in range(n_perm):
            mask = np.zeros(len(depth), dtype=bool)
            mask[rng.permutation(len(depth))[:keep.sum()]] = True
            both = mask[first] & mask[second]
            if both.any():
                null.append(switcher[both].mean())
        low, high = np.percentile(null, [2.5, 97.5])
        rows.append({
            "threshold": t, "% samples": 100 * keep.mean(), "% pairs": 100 * passed.mean(),
            "% switchers retained": 100 * passed[switcher].mean(),
            "% non-switchers retained": 100 * passed[~switcher].mean(),
            "pairs": int(passed.sum()), "% switchers in cohort": 100 * switcher[passed].mean(),
            "random removal": f"{100 * np.median(null):.1f} [{100 * low:.1f}, {100 * high:.1f}]",
            "p": permutation_p(np.abs(np.asarray(null) - base), abs(switcher[passed].mean() - base)),
        })
    rep.text("Retention when both samples of a pair must reach the threshold, and the share of switchers in the "
             "retained cohort compared with removing the same number of samples at random (median and 95% interval):")
    rep.table(fmt(pd.DataFrame(rows).set_index("threshold")))

    a, b = pairs.loc[switcher, "min_depth"], pairs.loc[~switcher, "min_depth"]
    rep.stat("Lower read depth of the two visits, switchers vs non-switchers",
             f"median {a.median():,.0f} vs {b.median():,.0f}, Mann-Whitney p = {mannwhitneyu(a, b).pvalue:.2g}, "
             f"rank-biserial = {rank_biserial(a, b):+.2f}")


def pair_retention_by_site(rep, pairs, thresholds):
    rep.h2("Paired subjects retained per body site")
    table = pd.DataFrame({"pairs": pairs.groupby("site").size()})
    for t in thresholds:
        table[f"% at {t:,}"] = (100 * (pairs["min_depth"] >= t).groupby(pairs["site"]).mean()).round(1)
    rep.table(table)


def rarefy(counts, depth, rng):
    present = np.flatnonzero(counts)
    out = np.zeros_like(counts)
    out[present] = rng.multivariate_hypergeometric(counts[present], depth)
    return out


def dissimilarity(pairs, matrix, column, rarefy_to=None, n_rarefactions=1, rng=None):
    """Bray-Curtis dissimilarity between the two visits of every pair."""
    out = []
    for s1, s2 in zip(pairs["s1"], pairs["s2"]):
        a, b = matrix[:, column[s1]], matrix[:, column[s2]]
        if rarefy_to is None:
            out.append(bray_curtis(a, b))
        else:
            out.append(np.mean([bray_curtis(rarefy(a, rarefy_to, rng), rarefy(b, rarefy_to, rng))
                                for _ in range(n_rarefactions)]))
    return np.asarray(out)


def change_scores(pairs):
    """Per subject: dissimilarity z-scored within body site, averaged over the subject's body sites."""
    per_site = pairs.groupby("site")["subject"].transform("size")
    p = pairs[per_site >= MIN_SITE_SUBJECTS]
    if p.empty:
        return None
    spread = p.groupby("site")["bc"].transform(lambda x: x.std(ddof=0))
    z = ((p["bc"] - p.groupby("site")["bc"].transform("mean")) / spread).where(spread > 0, 0.0)
    scores = p.assign(z=z).groupby("subject").agg(score=("z", "mean"), sites=("site", "nunique"),
                                                  switcher=("subject_switcher", "first"))
    scores = scores[scores["sites"] >= MIN_SITES]
    return scores if len(scores) >= MIN_SUBJECTS else None


def compare(scores):
    """Change score of switchers against non-switchers."""
    a, b = scores.loc[scores["switcher"], "score"], scores.loc[~scores["switcher"], "score"]
    if a.empty or b.empty:
        return None
    return {"subjects": len(scores), "median sites": scores["sites"].median(), "% switchers": 100 * len(a) / len(scores),
            "switchers": a.mean(), "non-switchers": b.mean(), "difference": a.mean() - b.mean(),
            "rank-biserial": rank_biserial(a, b), "p": mannwhitneyu(a, b).pvalue}


def longitudinal_change(rep, pairs, matrix, column, thresholds, n_perm, n_rarefactions, rng):
    """Between-visit change of switchers and non-switchers as the depth threshold rises."""
    rep.h2("Longitudinal change score")
    pairs = pairs[pairs["min_depth"] > 0].copy()
    pairs["bc"] = dissimilarity(pairs, matrix, column)
    status = pairs.groupby("subject")["switcher"].agg(["any", "all"])
    pairs["subject_switcher"] = pairs["subject"].map(status["any"])
    rep.stat("Subjects with paired samples", len(status))
    rep.stat("Subjects with visits sequenced at different centres at any body site", pct(int(status["any"].sum()), len(status)))
    rep.stat("of these, at some but not all body sites", int((status["any"] & ~status["all"]).sum()))

    rows, cohorts = [], {}
    for t in [0] + thresholds:
        passed = pairs[pairs["min_depth"] >= t]
        scores = change_scores(passed)
        result = compare(scores) if scores is not None else None
        if result is None:
            continue
        cohorts[t] = scores.index
        if t > 0:
            equal = passed.assign(bc=dissimilarity(passed, matrix, column, t, n_rarefactions, rng))
            equal = change_scores(equal)
            equal = compare(equal) if equal is not None else None
            if equal is not None:
                result.update({"rank-biserial (rarefied)": equal["rank-biserial"], "p (rarefied)": equal["p"]})
        rows.append({"threshold": t, **result})
    table = pd.DataFrame(rows).set_index("threshold")
    rep.text("Change score (within-subject Bray-Curtis dissimilarity, z-scored within body site, averaged over body "
             "sites) of subjects whose visits were sequenced at different centres against all other subjects. "
             "Rarefied columns: both samples of every pair subsampled to the threshold.")
    rep.table(fmt(table))

    trend = [t for t in table.index if table.loc[t, "subjects"] >= TREND_MIN_SUBJECTS]
    if len(trend) < 3:
        rep.text(f"Trend test not run: fewer than three thresholds retain {TREND_MIN_SUBJECTS} subjects.")
        return
    observed = np.polyfit(trend, table.loc[trend, "rank-biserial"], 1)[0]
    base = pairs[(pairs["min_depth"] >= trend[0]) & pairs["subject"].isin(cohorts[trend[0]])]
    subjects = np.asarray(cohorts[trend[0]])
    null = []
    for _ in range(n_perm):
        order = rng.permutation(subjects)
        values = []
        for t in trend:
            scores = change_scores(base[base["subject"].isin(order[:len(cohorts[t])])])
            result = compare(scores) if scores is not None else None
            values.append(np.nan if result is None else result["rank-biserial"])
        values = np.asarray(values)
        if np.isfinite(values).sum() >= 3:
            null.append(np.polyfit(np.asarray(trend)[np.isfinite(values)], values[np.isfinite(values)], 1)[0])
    low, high = np.percentile(null, [2.5, 97.5])
    rep.stat("Thresholds in the trend test", trend)
    rep.stat("Slope of the rank-biserial correlation per 1,000 reads", f"{1000 * observed:+.4f}")
    rep.stat("Slope when the same number of subjects is removed at random (nested)",
             f"median {1000 * np.median(null):+.4f}, 95% interval [{1000 * low:+.4f}, {1000 * high:+.4f}]")
    rep.stat("Two-sided permutation p", f"{permutation_p(null, observed, two_sided=True):.4f} ({len(null)} permutations)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--otu", required=True, help="otu_table_psn_v35.txt")
    ap.add_argument("--meta", required=True, help="v35_map_uniquebyPSN.txt")
    ap.add_argument("--out", default="reports/stage3_depth_thresholds.md")
    ap.add_argument("--site", default="Stool", help="body site of the paired cohort")
    ap.add_argument("--thresholds", type=int, nargs="+", default=THRESHOLDS)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-rarefactions", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    counts, _ = load_otu(args.otu)
    counts, linked, depth = link(counts, load_meta(args.meta))
    pairs = visit_pairs(linked, depth)
    paired = pd.unique(pairs[["s1", "s2"]].to_numpy().ravel())
    matrix = counts[paired].to_numpy().astype(np.int64)
    column = {sample: i for i, sample in enumerate(paired)}
    thresholds = sorted(args.thresholds)
    rng = np.random.default_rng(args.seed)

    rep = Report()
    rep.h1("Stage 3: read-depth thresholds in the HMP HMQCP v35 release")
    cohort_composition(rep, linked, depth, thresholds, args.n_perm, rng)
    paired_cohort(rep, pairs, args.site, thresholds, args.n_perm, rng)
    pair_retention_by_site(rep, pairs, thresholds)
    longitudinal_change(rep, pairs, matrix, column, thresholds, args.n_perm, args.n_rarefactions, rng)
    rep.save(args.out)


if __name__ == "__main__":
    main()
