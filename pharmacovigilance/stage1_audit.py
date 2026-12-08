"""Stage 1: exploratory audit of the FAERS extract along the eight quality dimensions."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from faers_common import (
    DEMOGRAPHIC_FIELDS, DRUG_CODES, DRUG_KEY_FIELDS, ISO_3166_ALPHA2, NARRATIVE_TEMPLATE,
    NON_DRUG_TERMS, REACTION_CODES, REPORT_CODES, REPORT_KEY_FIELDS,
    UNINFORMATIVE_INDICATIONS, Report, age_in_years, clean, date_precision, describe,
    is_placeholder, load_data, parse_dates, pct, reporter, valid_country,
)

NARRATIVE = "patient_summary_narrativeincludeclinical"
# Ages coded in months or days whose value lies in this range are counted as likely years.
MONTHS_LIKELY_YEARS = (18, 100)
DAYS_LIKELY_YEARS = (18, 120)
DOSE_UNITS = r"(?:mg|mcg|µg|ug|g|ml|iu|units?|meq|mmol|%)"


def missing_table(df, columns):
    cols = [c for c in columns if c in df.columns]
    missing = df[cols].isna().sum()
    return pd.DataFrame({"missing": missing, "missing_%": (100 * missing / len(df)).round(2)})


def missing_by_group(report, group, columns):
    out = report.groupby(group)[columns].agg(lambda s: round(100 * s.isna().mean(), 1))
    out.insert(0, "n_reports", report.groupby(group).size())
    return out.rename(columns=lambda c: f"{c}_missing_%" if c in columns else c)


def conformance(rpt, report, drug, reaction):
    rpt.h1("Conformance")

    rpt.h2("Coded fields")
    rows = []
    for df, codes in ((report, REPORT_CODES), (drug, DRUG_CODES), (reaction, REACTION_CODES)):
        for col, valid in codes.items():
            values = df[col].dropna().astype("string").str.strip()
            invalid = values[~values.isin(valid)]
            rows.append({"field": col, "populated": len(values), "invalid": len(invalid),
                         "invalid_%": round(100 * len(invalid) / max(len(values), 1), 3),
                         "examples": ", ".join(invalid.value_counts().head(5).index)})
    rpt.table(pd.DataFrame(rows).set_index("field"))

    rpt.h2("Country codes outside ISO 3166-1")
    for col in ("occurcountry", "primarysourcecountry"):
        values = clean(report[col].dropna())
        invalid = values[~values.isin(ISO_3166_ALPHA2)]
        rpt.stat(col, f"{pct(len(invalid), len(values))}; {invalid.value_counts().head(10).to_dict()}")

    rpt.h2("Date precision (%)")
    precision = {col: date_precision(df[col]).value_counts(normalize=True).mul(100).round(2)
                 for df, col in ((report, "receivedate"), (report, "receiptdate"),
                                 (drug, "drug_drugstartdate"), (drug, "drug_drugenddate"))}
    rpt.table(pd.DataFrame(precision).T.fillna(0))

    rpt.h2("Age unit")
    age = pd.to_numeric(report["patient_patientonsetage"], errors="coerce")
    unit = report["patient_patientonsetageunit"].astype("string")
    months, days = age[(unit == "802") & age.notna()], age[(unit == "804") & age.notna()]
    likely = months.between(*MONTHS_LIKELY_YEARS).sum() + days.between(*DAYS_LIKELY_YEARS).sum()
    rpt.table(unit[age.notna()].value_counts().to_frame("reports"))
    rpt.stat(f"Unit months, value {MONTHS_LIKELY_YEARS[0]}-{MONTHS_LIKELY_YEARS[1]}",
             pct(months.between(*MONTHS_LIKELY_YEARS).sum(), len(months)))
    rpt.stat(f"Unit days, value {DAYS_LIKELY_YEARS[0]}-{DAYS_LIKELY_YEARS[1]}",
             pct(days.between(*DAYS_LIKELY_YEARS).sum(), len(days)))
    rpt.stat("Unit months or days with a value that is likely years",
             pct(likely, len(months) + len(days)))

    rpt.h2("Non-pharmaceutical entries in the drug name field")
    names = clean(drug["drug_medicinalproduct"].dropna())
    non_drug = names[names.isin(NON_DRUG_TERMS)]
    rpt.stat("Drug records matching the non-drug term list", pct(len(non_drug), len(names)))
    rpt.table(non_drug.value_counts().head(15).to_frame("records"))
    with_dose = names.str.contains(rf"\d\s*{DOSE_UNITS}\b", case=False, regex=True)
    rpt.stat("Drug names containing a dose", pct(with_dose.sum(), len(names)))


def completeness(rpt, report, drug, reaction):
    rpt.h1("Completeness")

    rpt.h2("Missing values, report level")
    rpt.table(missing_table(report, REPORT_KEY_FIELDS))
    rpt.stat("Sex, age and weight all missing",
             pct(report[DEMOGRAPHIC_FIELDS].isna().all(axis=1).sum(), len(report)))

    rpt.h2("Missing values, drug level")
    rpt.table(missing_table(drug, DRUG_KEY_FIELDS))

    rpt.h2("Placeholder values counted as missing")
    rows = []
    for df, fields in ((report, REPORT_KEY_FIELDS), (drug, DRUG_KEY_FIELDS)):
        for col in fields:
            null = df[col].isna().sum()
            placeholder = is_placeholder(df[col].dropna()).sum()
            rows.append({"field": col, "missing_%": round(100 * null / len(df), 2),
                         "placeholder_%": round(100 * placeholder / len(df), 2),
                         "effective_missing_%": round(100 * (null + placeholder) / len(df), 2)})
    rpt.table(pd.DataFrame(rows).set_index("field"))

    rpt.h2("Co-missingness (phi coefficient)")
    short = lambda c: c.replace("patient_patient", "").replace("patient_", "").replace("primarysource_", "")
    rpt.table(report[REPORT_KEY_FIELDS].isna().astype(int).corr().round(3).rename(index=short, columns=short))

    targets = DEMOGRAPHIC_FIELDS + ["occurcountry"]
    groups = report.assign(reporter=reporter(report),
                           country=valid_country(report["primarysourcecountry"]),
                           seriousness=report["serious"].astype("string").map({"1": "serious", "2": "not serious"}))
    rpt.h2("Missing values by reporter type")
    rpt.table(missing_by_group(groups, "reporter", targets))
    rpt.h2("Missing values by source country (ten largest)")
    top = groups["country"].value_counts().head(10).index
    rpt.table(missing_by_group(groups[groups["country"].isin(top)], "country", targets).loc[top])
    rpt.h2("Missing values by seriousness")
    rpt.table(missing_by_group(groups, "seriousness", targets))

    rpt.h2("Missing values by drug role")
    roles = drug.assign(role=drug["drug_drugcharacterization"].astype("string")
                        .map({"1": "suspect", "2": "concomitant", "3": "interacting"}))
    fields = [c for c in DRUG_KEY_FIELDS if c not in ("drug_drugcharacterization", "drug_actiondrug")]
    rpt.table(missing_by_group(roles, "role", fields).rename(columns=lambda c: c.replace("drug_", "")))

    rpt.h2("Association between missingness and report properties")
    rpt.text("Numeric properties: Mann-Whitney U with rank-biserial correlation (positive when "
             "values are larger in reports where the field is missing). Categorical properties: "
             "chi-squared test with Cramér's V.")
    features = report[["safetyreportid"]].assign(
        n_drugs=report["safetyreportid"].map(drug.groupby("safetyreportid").size()).fillna(0),
        n_reactions=report["safetyreportid"].map(reaction.groupby("safetyreportid").size()).fillna(0),
        reporter=reporter(report).fillna("not reported"),
        serious=report["serious"].astype("string").fillna("not reported"))
    rows = []
    for target in targets:
        missing = report[target].isna()
        if missing.all() or not missing.any():
            continue
        for col in ("n_drugs", "n_reactions"):
            x, y = features.loc[missing, col], features.loc[~missing, col]
            u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
            rows.append({"field": target, "property": col, "test": "Mann-Whitney U", "p": f"{p:.2e}",
                         "effect": round(2 * u / (len(x) * len(y)) - 1, 3),
                         "median_if_missing": x.median(), "median_if_present": y.median()})
        for col in ("reporter", "serious"):
            table = pd.crosstab(missing, features[col])
            chi2, p = stats.chi2_contingency(table)[:2]
            v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
            rows.append({"field": target, "property": col, "test": "chi-squared", "p": f"{p:.2e}",
                         "effect": round(v, 3)})
    rpt.table(pd.DataFrame(rows).set_index(["field", "property"]).fillna(""))


def plausibility(rpt, report, drug, reaction):
    rpt.h1("Plausibility")
    years = age_in_years(report).dropna()
    weight = pd.to_numeric(report["patient_patientweight"], errors="coerce").dropna()
    rpt.stat("Age in years", describe(years))
    rpt.stat("Negative ages", pct((years < 0).sum(), len(years)))
    rpt.stat("Weight in kg", describe(weight))
    rpt.stat("Weight <= 0", pct((weight <= 0).sum(), len(weight)))
    rpt.stat("Drugs per report", describe(drug.groupby("safetyreportid").size()))
    rpt.stat("Reactions per report", describe(reaction.groupby("safetyreportid").size()))

    rpt.h2("Dates")
    received, receipt = parse_dates(report["receivedate"]), parse_dates(report["receiptdate"])
    both = received.notna() & receipt.notna()
    rpt.stat("Receipt date before receive date", pct((receipt[both] < received[both]).sum(), both.sum()))

    start, end = parse_dates(drug["drug_drugstartdate"]), parse_dates(drug["drug_drugenddate"])
    both = start.notna() & end.notna()
    duration = (end[both] - start[both]).dt.days
    day_precision = ((date_precision(drug.loc[both, "drug_drugstartdate"]) == "day")
                     & (date_precision(drug.loc[both, "drug_drugenddate"]) == "day"))
    rpt.stat("Drug records with start and end date", pct(both.sum(), len(drug)))
    rpt.stat("Duration in days", describe(duration))
    rpt.stat("End before start", pct((duration < 0).sum(), both.sum()))
    rpt.stat("Duration of zero days", pct((duration == 0).sum(), both.sum()))
    rpt.stat("Duration of zero days, both dates given to the day",
             pct(((duration == 0) & day_precision).sum(), both.sum()))


def uniqueness(rpt, report, drug):
    rpt.h1("Uniqueness")
    duplicated = report["safetyreportid"].duplicated(keep=False)
    version = pd.to_numeric(report["safetyreportversion"], errors="coerce")
    rpt.stat("Reports sharing a safetyreportid", pct(duplicated.sum(), len(report)))
    rpt.stat("Reports with version > 1", pct((version > 1).sum(), len(report)))
    rpt.stat("Reports with a duplicate reference", pct(report["reportduplicate"].notna().sum(), len(report)))

    rpt.h2("Drug names")
    named = drug[drug["drug_medicinalproduct"].notna()]
    name = clean(named["drug_medicinalproduct"])
    mapped = named["drug_openfda_generic_name"].notna()
    substance = named["drug_activesubstance_activesubstancename"].notna()
    rpt.stat("Drug records mapped by openFDA", pct(mapped.sum(), len(named)))
    rpt.stat("Unmapped records with an active substance name", pct((~mapped & substance).sum(), (~mapped).sum()))
    mapped_names, unmapped_names = set(name[mapped]), set(name[~mapped])
    rpt.stat("Distinct names", f"{name.nunique():,}")
    rpt.stat("Names mapped in some records and unmapped in others", f"{len(mapped_names & unmapped_names):,}")
    rpt.stat("Names never mapped", f"{len(unmapped_names - mapped_names):,}")
    rpt.table(name[~mapped].value_counts().head(20).to_frame("unmapped records"))

    rpt.h2("Distinct drug names under normalisation")
    raw = named["drug_medicinalproduct"].astype("string")
    spaced = name.str.replace(r"\s+", " ", regex=True).str.strip(" .-/")
    no_dose = spaced.str.replace(rf"\s*\d+(?:\.\d+)?\s*{DOSE_UNITS}\b", "", regex=True, case=False).str.strip()
    levels = {"as reported": raw, "case and outer whitespace": name,
              "inner whitespace and trailing punctuation": spaced, "dose removed": no_dose}
    rpt.table(pd.Series({k: v.nunique() for k, v in levels.items()}).to_frame("distinct names"))
    rpt.stat("Names removed by normalisation", pct(raw.nunique() - no_dose.nunique(), raw.nunique()))


def timeliness(rpt, report):
    rpt.h1("Timeliness")
    received = parse_dates(report["receivedate"]).dropna()
    rpt.stat("Receive dates", f"{received.min().date()} to {received.max().date()}")
    rpt.h2("Reports by receive year")
    rpt.table(received.dt.year.value_counts().sort_index().to_frame("reports"))
    rpt.h2("Reports by receive month")
    rpt.table(received.dt.to_period("M").value_counts().sort_index().to_frame("reports"))


def representativeness(rpt, report, drug):
    rpt.h1("Representativeness")
    n = len(report)
    rpt.h2("Source country (share of all reports)")
    country = valid_country(report["primarysourcecountry"]).value_counts()
    rpt.table(pd.DataFrame({"reports": country, "share_%": (100 * country / n).round(2)}).head(20))
    rpt.stat("Reports without a valid source country", pct(n - country.sum(), n))

    rpt.h2("Reporter type (share of all reports)")
    kind = reporter(report).fillna("not reported").value_counts()
    rpt.table(pd.DataFrame({"reports": kind, "share_%": (100 * kind / n).round(2)}))

    rpt.h2("Most frequent drug names")
    names = clean(drug["drug_medicinalproduct"].dropna()).value_counts()
    rpt.stat("Share of drug records covered by the 100 most frequent names",
             f"{100 * names.head(100).sum() / names.sum():.1f}%")
    rpt.table(names.head(20).to_frame("records"))


def quality_score(report, drug):
    """Number of informative fields per report (0-7)."""
    suspect = drug[drug["drug_drugcharacterization"].astype("string") == "1"]
    indication = clean(suspect["drug_drugindication"])
    informative = indication.notna() & ~indication.isin(UNINFORMATIVE_INDICATIONS) & ~is_placeholder(indication)
    dose = drug["drug_drugdosagetext"].astype("string")
    numeric_dose = dose.str.contains(r"\d", regex=True).fillna(False) & ~is_placeholder(dose)
    narrative = clean(report[NARRATIVE])
    parts = pd.DataFrame({
        "sex": report["patient_patientsex"].notna(),
        "age": pd.to_numeric(report["patient_patientonsetage"], errors="coerce").notna(),
        "weight": pd.to_numeric(report["patient_patientweight"], errors="coerce").notna(),
        "country": report["occurcountry"].notna(),
        "narrative": narrative.notna() & ~narrative.str.match(NARRATIVE_TEMPLATE).fillna(False),
        "indication": report["safetyreportid"].isin(suspect.loc[informative, "safetyreportid"]),
        "dosage": report["safetyreportid"].isin(drug.loc[numeric_dose, "safetyreportid"]),
    }).astype(int)
    return parts.assign(score=parts.sum(axis=1))


def informativeness(rpt, report, drug, reaction):
    rpt.h1("Informativeness")

    rpt.h2("Narrative")
    narrative = clean(report[NARRATIVE].dropna())
    rpt.stat("Reports with a narrative", pct(len(narrative), len(report)))
    rpt.stat("Narratives that are the release template",
             pct(narrative.str.match(NARRATIVE_TEMPLATE).sum(), len(narrative)))
    rpt.table(narrative.value_counts().head(5).to_frame("reports"))

    rpt.h2("Indication")
    indication = clean(drug["drug_drugindication"].dropna())
    uninformative, placeholder = indication.isin(UNINFORMATIVE_INDICATIONS), is_placeholder(indication)
    vague = uninformative | placeholder
    rpt.stat("Populated indications", pct(len(indication), len(drug)))
    rpt.stat("Uninformative terms among populated", pct(uninformative.sum(), len(indication)))
    rpt.stat("Placeholder values among populated", pct(placeholder.sum(), len(indication)))
    rpt.stat("Either", pct(vague.sum(), len(indication)))
    rpt.table(indication[vague].value_counts().head(15).to_frame("records"))

    pairs = drug[["safetyreportid", "drug_drugindication"]].dropna()
    pairs = pairs.assign(term=clean(pairs["drug_drugindication"]))
    reactions = reaction[["safetyreportid", "reactionmeddrapt"]].dropna()
    reactions = reactions.assign(term=clean(reactions["reactionmeddrapt"]))
    same = pairs.merge(reactions, on=["safetyreportid", "term"])
    with_both = set(pairs["safetyreportid"]) & set(reactions["safetyreportid"])
    rpt.stat("Reports in which a reaction term equals an indication",
             pct(same["safetyreportid"].nunique(), len(with_both)))
    rpt.table(same.drop_duplicates(["safetyreportid", "term"])["term"].value_counts().head(15).to_frame("reports"))

    rpt.h2("Dosage text")
    dose = drug["drug_drugdosagetext"].astype("string")
    placeholders = is_placeholder(dose.dropna()).sum()
    numeric = (dose.str.contains(r"\d", regex=True).fillna(False) & ~is_placeholder(dose)).sum()
    rpt.stat("Missing", pct(dose.isna().sum(), len(drug)))
    rpt.stat("Missing or placeholder", pct(dose.isna().sum() + placeholders, len(drug)))
    rpt.stat("Contains a number", pct(numeric, len(drug)))

    rpt.h2("Report quality score")
    rpt.text("One point each for sex, age, weight, occurrence country, a narrative other than the "
             "release template, an informative indication for a suspect drug, and a dosage text "
             "containing a number.")
    score = quality_score(report, drug)
    rpt.table(score["score"].value_counts().sort_index().to_frame("reports"))
    rpt.table((100 * score.drop(columns="score").mean()).round(1).to_frame("reports_%"))
    grouped = score.assign(reporter=reporter(report), country=valid_country(report["primarysourcecountry"]),
                           seriousness=report["serious"].astype("string").map({"1": "serious", "2": "not serious"}))
    summary = lambda by: grouped.groupby(by)["score"].agg(["mean", "median", "count"]).round(2)
    rpt.table(summary("reporter"))
    rpt.table(summary("seriousness"))
    top = grouped["country"].value_counts().head(10).index
    rpt.table(summary("country").loc[top].sort_values("mean", ascending=False))


def referential_integrity(rpt, report, drug, reaction):
    rpt.h1("Referential integrity")
    ids = set(report["safetyreportid"])
    drug_ids, reaction_ids = set(drug["safetyreportid"]), set(reaction["safetyreportid"])
    suspect_ids = set(drug.loc[drug["drug_drugcharacterization"].astype("string") == "1", "safetyreportid"])
    rpt.stat("Drug records without a report", pct((~drug["safetyreportid"].isin(ids)).sum(), len(drug)))
    rpt.stat("Reaction records without a report", pct((~reaction["safetyreportid"].isin(ids)).sum(), len(reaction)))
    rpt.stat("Reports without a drug", pct(len(ids - drug_ids), len(ids)))
    rpt.stat("Reports without a reaction", pct(len(ids - reaction_ids), len(ids)))
    rpt.stat("Reports without a suspect drug", pct(len(ids - suspect_ids), len(ids)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", default="reports/stage1_audit.md")
    args = parser.parse_args()
    report, drug, reaction = load_data(args.data_dir)

    rpt = Report()
    rpt.h1("FAERS Stage 1: exploratory audit")
    rpt.text(f"{len(report):,} reports, {len(drug):,} drug records, {len(reaction):,} reaction records.")
    conformance(rpt, report, drug, reaction)
    completeness(rpt, report, drug, reaction)
    plausibility(rpt, report, drug, reaction)
    uniqueness(rpt, report, drug)
    timeliness(rpt, report)
    representativeness(rpt, report, drug)
    informativeness(rpt, report, drug, reaction)
    referential_integrity(rpt, report, drug, reaction)
    rpt.save(args.out)


if __name__ == "__main__":
    main()
