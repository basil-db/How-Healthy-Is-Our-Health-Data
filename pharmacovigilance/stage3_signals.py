"""Stage 3: effect of report composition on disproportionality (PRR) signal detection."""

from __future__ import annotations

import argparse
import os

import pandas as pd

from faers_common import Report, build_index, load_data, pair_prr

HERE = os.path.dirname(os.path.abspath(__file__))
# A reference pair is evaluated if the drug appears in at least this many reports.
MIN_DRUG_REPORTS_FULL = 10
MIN_DRUG_REPORTS_SUBSET = 30


def load_omop(path):
    """OMOP reference set (Ryan et al. 2013): drug, outcome, label, outcome_meddra_terms."""
    df = pd.read_csv(path)
    return pd.DataFrame({
        "drug": df["drug"].str.upper().str.strip(),
        "reaction": df["outcome"].str.strip(),
        "label": df["label"].str.lower().str.strip(),
        "drug_names": df["drug"].str.upper().str.strip().map(lambda d: [d]),
        "reaction_terms": df["outcome_meddra_terms"].str.upper().str.split("|").map(
            lambda terms: [t.strip() for t in terms if t.strip()]),
    })


def load_pairs(path):
    """Drug-reaction reference pairs: drug_names ('|'-separated), reaction, label, source."""
    df = pd.read_csv(path)
    names = df["drug_names"].str.upper().str.split("|")
    return pd.DataFrame({
        "drug": names.str[0],
        "reaction": df["reaction"].str.upper().str.strip(),
        "label": df["label"],
        "drug_names": names,
        "reaction_terms": df["reaction"].str.upper().str.strip().map(lambda r: [r]),
    })


def evaluate(pairs, index, subsets):
    """PRR of every pair in every subset of reports, one row per pair."""
    out = pairs[["drug", "reaction", "label"]].copy()
    for name, ids in subsets.items():
        results = [pair_prr(index, p.drug_names, p.reaction_terms, ids) for p in pairs.itertuples()]
        for key in ("n_drug", "a", "PRR", "PRR_lower", "PRR_upper", "signal"):
            out[f"{key}_{name}"] = [r[key] for r in results]
    return out


def seriousness(rpt, report, index, pairs):
    rpt.h1("Restriction to serious reports")
    ids = set(report["safetyreportid"])
    serious = set(report.loc[report["serious"].astype("string") == "1", "safetyreportid"])
    subsets = {"full": ids, "serious": serious, "nonserious": ids - serious}
    res = evaluate(pairs, index, subsets)
    res = res[(res["n_drug_full"] >= MIN_DRUG_REPORTS_FULL) & res["PRR_full"].notna()]
    rpt.text(f"Pairs are evaluated if the drug appears in at least {MIN_DRUG_REPORTS_FULL} reports "
             "and the PRR is defined in the full dataset. A pair without a defined PRR in a subset "
             "counts as not detected there.")

    positive, negative = res[res["label"] == "positive"], res[res["label"] == "negative"]
    rows = []
    for name, subset_ids in subsets.items():
        detected = int(positive[f"signal_{name}"].sum())
        rows.append({"subset": name, "reports": len(subset_ids),
                     "positives_detected": f"{detected}/{len(positive)}",
                     "sensitivity": round(detected / len(positive), 3),
                     "specificity": round(1 - negative[f"signal_{name}"].mean(), 3),
                     "PRR_defined": int(res[f"PRR_{name}"].notna().sum())})
    rpt.table(pd.DataFrame(rows).set_index("subset"))

    res = res.assign(ratio_serious=res["PRR_serious"] / res["PRR_full"],
                     ratio_nonserious=res["PRR_nonserious"] / res["PRR_full"])
    rpt.h2("Median PRR ratio relative to the full dataset")
    ratios = res.groupby(["label", "reaction"])[["ratio_serious", "ratio_nonserious"]].median()
    ratios.insert(0, "pairs", res.groupby(["label", "reaction"]).size())
    rpt.table(ratios.round(3).reset_index().set_index("label"))
    rpt.table(res.groupby("label")[["ratio_serious", "ratio_nonserious"]].median().round(3))

    rpt.h2("All pairs")
    columns = ["drug", "reaction", "label", "n_drug_full", "PRR_full", "signal_full",
               "PRR_serious", "signal_serious", "PRR_nonserious", "signal_nonserious"]
    rpt.table(res.sort_values(["label", "PRR_full"], ascending=False)[columns].round(2).set_index("drug"),
              max_rows=len(res))


def reporter_type(rpt, report, index, pairs):
    rpt.h1("Restriction to one reporter type")
    code = report["primarysource_qualification"].astype("string").str.strip()
    subsets = {"full": set(report["safetyreportid"]),
               "physician": set(report.loc[code == "1", "safetyreportid"]),
               "consumer": set(report.loc[code == "5", "safetyreportid"])}
    res = evaluate(pairs, index, subsets)
    res = res[(res["n_drug_physician"] >= MIN_DRUG_REPORTS_SUBSET)
              & (res["n_drug_consumer"] >= MIN_DRUG_REPORTS_SUBSET)
              & res["PRR_physician"].notna() & res["PRR_consumer"].notna()]
    both = res[["PRR_physician", "PRR_consumer"]]
    res = res.assign(fold=both.max(axis=1) / both.min(axis=1),
                     disagree=res["signal_physician"] != res["signal_consumer"])

    rpt.text(f"Pairs are compared if the drug appears in at least {MIN_DRUG_REPORTS_SUBSET} physician "
             "and consumer reports and the PRR is defined in both.")
    rpt.stat("Reports", ", ".join(f"{k} {len(v):,}" for k, v in subsets.items()))
    rpt.stat("Pairs compared", f"{len(res)} of {len(pairs)}")
    rpt.stat("Median fold difference between physician and consumer PRR", f"{res['fold'].median():.2f}")
    rpt.stat("Largest fold difference", f"{res['fold'].max():.2f}")
    rpt.stat("Pairs with PRR lower in physician reports",
             f"{int((res['PRR_physician'] < res['PRR_consumer']).sum())} of {len(res)}")
    rpt.stat("Pairs on opposite sides of the signal criteria", f"{int(res['disagree'].sum())} of {len(res)}")

    columns = ["drug", "reaction", "label", "PRR_full", "n_drug_physician", "PRR_physician",
               "PRR_lower_physician", "PRR_upper_physician", "signal_physician",
               "n_drug_consumer", "PRR_consumer", "PRR_lower_consumer", "PRR_upper_consumer",
               "signal_consumer", "fold", "disagree"]
    rpt.table(res.sort_values("fold", ascending=False)[columns].round(2).set_index("drug"), max_rows=len(res))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--omop", default=os.path.join(HERE, "reference", "omop_reference_set.csv"))
    parser.add_argument("--pairs", default=os.path.join(HERE, "reference", "drug_reaction_pairs.csv"))
    parser.add_argument("--out", default="reports/stage3_signals.md")
    args = parser.parse_args()
    report, drug, reaction = load_data(args.data_dir)
    index = build_index(drug, reaction)

    rpt = Report()
    rpt.h1("FAERS Stage 3: downstream impact on signal detection")
    rpt.text("Signal criteria (Evans et al. 2001): PRR >= 2, chi-squared >= 4, at least 3 cases. "
             "Drugs are matched on the reported product name.")
    seriousness(rpt, report, index, load_omop(args.omop))
    reporter_type(rpt, report, index, load_pairs(args.pairs))
    rpt.save(args.out)


if __name__ == "__main__":
    main()
