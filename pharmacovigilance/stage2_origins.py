"""Stage 2: associations between report properties and who reported, from where, and how."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations

import pandas as pd

from faers_common import (
    Report, clean, load_data, parse_dates, pct, reporter, suspect_drugs, valid_country,
)

# Drug-level statistics are computed for drugs named as suspect in at least this many reports.
MIN_DRUG_REPORTS = 500
# Reaction terms are compared between reporter types if both used them at least this often.
MIN_TERM_COUNT = 100
PEAK_MONTH_SHARE = 0.30
SINGLE_REPORTER_SHARE = 0.90

# Population in millions (World Bank and UN estimates, 2023-2024, rounded).
WORLD_POPULATION_M = 8100
COUNTRY_POPULATION_M = {
    "US": 334.9, "CA": 40.1, "GB": 67.7, "FR": 68.2, "JP": 123.3, "CN": 1412.0, "DE": 84.5,
    "IT": 58.9, "ES": 48.1, "AU": 26.6, "BR": 216.4, "IN": 1441.7, "KR": 51.7, "MX": 129.4,
    "RU": 143.8, "NL": 17.9, "PL": 36.8, "SE": 10.6, "CH": 9.0, "BE": 11.7, "PT": 10.3,
    "AT": 9.1, "IE": 5.3, "CO": 52.1, "AR": 46.7, "TR": 85.8, "ZA": 60.4, "IL": 9.8,
    "DK": 5.9, "NO": 5.5, "NZ": 5.2, "FI": 5.6, "CZ": 10.9, "GR": 10.3, "HU": 9.6,
    "RO": 19.1, "TW": 23.4, "TH": 71.8, "PH": 117.3, "EG": 112.7,
}


def prepare(report):
    return report.assign(
        country=valid_country(report["primarysourcecountry"]),
        reporter=reporter(report),
        is_serious=(report["serious"].astype("string") == "1").fillna(False),
        seriousness=report["serious"].astype("string").map({"1": "serious", "2": "not serious"}),
        month=parse_dates(report["receivedate"]).dt.to_period("M"),
    )


def rate_table(df, by, column="is_serious", name="serious_%"):
    out = df.groupby(by)[column].agg(["size", "mean"])
    return pd.DataFrame({"n": out["size"], name: (100 * out["mean"]).round(1)})


def geography_and_seriousness(rpt, report):
    rpt.h1("P1. Geography, reporter type and seriousness")

    rpt.h2("Share of reports relative to share of world population")
    counts = report["country"].value_counts()
    share = 100 * counts / counts.sum()
    population = 100 * pd.Series(COUNTRY_POPULATION_M) / WORLD_POPULATION_M
    table = pd.DataFrame({"reports": counts, "report_share_%": share.round(2),
                          "population_share_%": population.round(2),
                          "ratio": (share / population).round(2)}).dropna()
    rpt.table(table.sort_values("reports", ascending=False))

    top = counts.head(20).index
    by_country = report[report["country"].isin(top)]
    rpt.h2("Seriousness by source country (twenty largest)")
    rpt.table(rate_table(by_country, "country").sort_values("serious_%", ascending=False))
    rpt.h2("Seriousness by reporter type")
    rpt.table(rate_table(report, "reporter"))
    rpt.h2("Reporter type by source country (%)")
    mix = pd.crosstab(by_country["country"], by_country["reporter"], normalize="index")
    rpt.table((100 * mix).round(1).loc[top])

    flags = {"seriousnessdeath": "death", "seriousnesshospitalization": "hospitalisation",
             "seriousnesslifethreatening": "life-threatening", "seriousnessdisabling": "disabling",
             "seriousnesscongenitalanomali": "congenital anomaly"}
    rpt.h2("Seriousness criteria by source country (%)")
    criteria = (by_country[list(flags)].astype("string") == "1").fillna(False).rename(columns=flags)
    rpt.table((100 * criteria.groupby(by_country["country"]).mean()).round(1).loc[top])


def reporter_vocabulary(rpt, report, reaction):
    rpt.h1("P2. Reaction terms by reporter type")
    terms = reaction[["safetyreportid", "reactionmeddrapt"]].merge(
        report[["safetyreportid", "reporter"]], on="safetyreportid")
    terms = terms.assign(term=clean(terms["reactionmeddrapt"]))
    consumer = terms[terms["reporter"] == "Consumer"]
    physician = terms[terms["reporter"] == "Physician"]

    table = pd.DataFrame({"consumer": consumer["term"].value_counts(),
                          "physician": physician["term"].value_counts()}).dropna().astype(int)
    table = table[(table >= MIN_TERM_COUNT).all(axis=1)]
    table["ratio"] = (table["consumer"] / len(consumer)) / (table["physician"] / len(physician))
    table = table.sort_values(["ratio", "consumer"], ascending=False).round(2)
    rpt.text(f"Ratio of a term's relative frequency in consumer reports to that in physician "
             f"reports, for terms used at least {MIN_TERM_COUNT} times by each.")
    rpt.h2("Terms relatively more frequent in consumer reports")
    rpt.table(table.head(20))
    rpt.h2("Terms relatively more frequent in physician reports")
    rpt.table(table.tail(20).iloc[::-1])

    rpt.h2("Vocabulary size")
    by_type = terms.dropna(subset=["term", "reporter"]).groupby("reporter")["term"]
    size = by_type.size().min()
    sample = terms.dropna(subset=["term", "reporter"]).groupby("reporter")["term"].sample(size, random_state=0)
    vocabulary = pd.DataFrame({"reactions": by_type.size(), "distinct_terms": by_type.nunique()})
    vocabulary["distinct_per_1000"] = (1000 * vocabulary["distinct_terms"] / vocabulary["reactions"]).round(1)
    vocabulary[f"distinct_in_sample_of_{size}"] = sample.groupby(terms["reporter"]).nunique()
    rpt.table(vocabulary)


def reporting_concentration(rpt, report, suspect):
    rpt.h1("P3. Concentration of reporting")
    rpt.text(f"Drugs named as suspect in at least {MIN_DRUG_REPORTS:,} reports.")
    info = suspect.merge(report[["safetyreportid", "month", "reporter", "country"]], on="safetyreportid")

    dated = info.dropna(subset=["month"])
    monthly = dated.groupby(["name", "month"]).size()
    total = monthly.groupby("name").sum()
    peak = pd.DataFrame({"reports": total,
                         "peak_month": monthly.groupby("name").idxmax().map(lambda key: str(key[1])),
                         "peak_month_%": (100 * monthly.groupby("name").max() / total).round(1)})
    peak = peak[peak["reports"] >= MIN_DRUG_REPORTS]
    spiky = peak[peak["peak_month_%"] > 100 * PEAK_MONTH_SHARE]
    rpt.h2(f"Drugs with more than {PEAK_MONTH_SHARE:.0%} of reports received in one month")
    rpt.stat("Drugs", f"{len(spiky):,} of {len(peak):,}")
    rpt.table(spiky.sort_values("peak_month_%", ascending=False))

    def top_share(column):
        shares = info.dropna(subset=[column]).groupby("name")[column].value_counts(normalize=True)
        best = shares.groupby("name").idxmax().map(lambda key: key[1])
        return best, (100 * shares.groupby("name").max()).round(1)

    kind, kind_share = top_share("reporter")
    country, country_share = top_share("country")
    table = pd.DataFrame({"reports": info.groupby("name").size(), "reporter": kind,
                          "reporter_%": kind_share, "country": country, "country_%": country_share})
    table = table[table["reports"] >= MIN_DRUG_REPORTS]
    single = table[table["reporter_%"] > 100 * SINGLE_REPORTER_SHARE]
    rpt.h2(f"Drugs with more than {SINGLE_REPORTER_SHARE:.0%} of reports from one reporter type")
    rpt.stat("Drugs", f"{len(single):,} of {len(table):,}")
    rpt.table(single.sort_values("reporter_%", ascending=False))


def brand_and_generic(rpt, report, drug):
    rpt.h1("P4. Brand and generic names")
    rpt.text("A suspect drug record counts as a generic entry when the reported product name "
             "equals the active substance name, and as a brand entry otherwise.")
    records = drug.loc[drug["drug_drugcharacterization"].astype("string") == "1",
                       ["safetyreportid", "drug_medicinalproduct", "drug_activesubstance_activesubstancename"]].dropna()
    substance = clean(records["drug_activesubstance_activesubstancename"])
    records = records.assign(
        substance=substance,
        entry=(clean(records["drug_medicinalproduct"]) == substance).map({True: "generic", False: "brand"}),
    ).merge(report[["safetyreportid", "reporter", "is_serious"]], on="safetyreportid")

    rpt.table(rate_table(records, "entry"))
    rpt.h2("Reporter type by entry (%)")
    rpt.table((100 * pd.crosstab(records["entry"], records["reporter"], normalize="index")).round(1))

    rpt.h2("Seriousness under the brand and the generic name of the same substance")
    rpt.text(f"Substances with at least {MIN_DRUG_REPORTS:,} suspect records under each.")
    per = records.groupby(["substance", "entry"])["is_serious"].agg(["size", "mean"]).unstack("entry").dropna()
    per = per[(per["size"] >= MIN_DRUG_REPORTS).all(axis=1)]
    table = pd.DataFrame({"brand_records": per["size"]["brand"].astype(int),
                          "generic_records": per["size"]["generic"].astype(int),
                          "brand_serious_%": (100 * per["mean"]["brand"]).round(1),
                          "generic_serious_%": (100 * per["mean"]["generic"]).round(1)})
    table["difference"] = (table["brand_serious_%"] - table["generic_serious_%"]).round(1)
    rpt.stat("Substances", f"{len(table):,}")
    rpt.stat("Mean difference, brand minus generic (percentage points)", f"{table['difference'].mean():+.1f}")
    rpt.stat("Mean absolute difference (percentage points)", f"{table['difference'].abs().mean():.1f}")
    rpt.table(table.sort_values("difference", key=abs, ascending=False).head(25))


def co_reported_drugs(rpt, suspect):
    rpt.h1("P5. Co-reported suspect drugs")
    rpt.text(f"Drugs named as suspect in at least {MIN_DRUG_REPORTS:,} reports.")
    n_reports = suspect.groupby("name").size()
    frequent = suspect[suspect["name"].isin(n_reports[n_reports >= MIN_DRUG_REPORTS].index)]
    per_report = frequent.groupby("safetyreportid")["name"].agg(sorted)
    multiple = per_report[per_report.map(len) >= 2]
    rpt.stat("Reports with two or more of these drugs", f"{len(multiple):,}")

    pairs = Counter(pair for names in multiple for pair in combinations(names, 2))
    rows = []
    for (a, b), together in pairs.most_common(30):
        rows.append({"drug_A": a, "drug_B": b, "together": together,
                     "A_reports": n_reports[a], "B_reports": n_reports[b],
                     "A_with_B_%": round(100 * together / n_reports[a], 1),
                     "B_with_A_%": round(100 * together / n_reports[b], 1),
                     "jaccard": round(together / (n_reports[a] + n_reports[b] - together), 3)})
    rpt.h2("Most frequently co-reported pairs")
    rpt.table(pd.DataFrame(rows))

    with_other = frequent[frequent["safetyreportid"].isin(multiple.index)].groupby("name").size()
    table = pd.DataFrame({"reports": frequent.groupby("name").size(), "with_another": with_other}).fillna(0)
    table["with_another_%"] = (100 * table["with_another"] / table["reports"]).round(1)
    rpt.h2("Share of a drug's reports that name another of these drugs")
    rpt.table(table.sort_values("with_another_%", ascending=False).head(30))


def name_resolution(rpt, report, drug):
    rpt.h1("openFDA drug-name mapping by report source")
    records = drug.loc[drug["drug_medicinalproduct"].notna(), ["safetyreportid", "drug_openfda_generic_name"]]
    records = records.assign(unmapped=records["drug_openfda_generic_name"].isna()).merge(
        report[["safetyreportid", "reporter", "country", "seriousness"]], on="safetyreportid")
    per_report = records.groupby("safetyreportid")["unmapped"]
    rpt.stat("Unmapped drug records", pct(records["unmapped"].sum(), len(records)))
    rpt.stat("Reports with at least one unmapped drug", pct(per_report.any().sum(), per_report.ngroups))
    rpt.stat("Reports with no mapped drug", pct(per_report.all().sum(), per_report.ngroups))
    top = records["country"].value_counts().head(15).index
    for by, df in (("reporter", records), ("country", records[records["country"].isin(top)]),
                   ("seriousness", records)):
        rpt.h2(f"Unmapped drug records by {by}")
        rpt.table(rate_table(df, by, "unmapped", "unmapped_%").sort_values("unmapped_%", ascending=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", default="reports/stage2_origins.md")
    args = parser.parse_args()
    report, drug, reaction = load_data(args.data_dir)
    report = prepare(report)
    suspect = suspect_drugs(drug)

    rpt = Report()
    rpt.h1("FAERS Stage 2: origin analysis")
    geography_and_seriousness(rpt, report)
    reporter_vocabulary(rpt, report, reaction)
    reporting_concentration(rpt, report, suspect)
    brand_and_generic(rpt, report, drug)
    co_reported_drugs(rpt, suspect)
    name_resolution(rpt, report, drug)
    rpt.save(args.out)


if __name__ == "__main__":
    main()
