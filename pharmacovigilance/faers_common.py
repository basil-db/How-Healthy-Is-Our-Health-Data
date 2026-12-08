"""Shared constants and helpers for the FAERS (openFDA) analyses."""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

# Coded fields, as documented in the openFDA drug adverse event reference (ICH E2B).
QUALIFICATION = {
    "1": "Physician",
    "2": "Pharmacist",
    "3": "Other health professional",
    "4": "Lawyer",
    "5": "Consumer",
}
REPORT_CODES = {
    "patient_patientsex": {"0", "1", "2"},
    "serious": {"1", "2"},
    "reporttype": {"1", "2", "3", "4"},
    "primarysource_qualification": set(QUALIFICATION),
    "patient_patientonsetageunit": {"800", "801", "802", "803", "804", "805"},
}
DRUG_CODES = {
    "drug_drugcharacterization": {"1", "2", "3"},
    "drug_actiondrug": {"1", "2", "3", "4", "5", "6"},
    "drug_drugadministrationroute": {f"{i:03d}" for i in range(1, 68)},
}
REACTION_CODES = {"reactionoutcome": {"1", "2", "3", "4", "5", "6"}}

ISO_3166_ALPHA2 = set("""
AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR BS
BT BV BW BY BZ CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ DE DJ DK DM DO DZ EC EE
EG EH ER ES ET FI FJ FK FM FO FR GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY HK HM
HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP KE KG KH KI KM KN KP KR KW KY KZ LA LB LC
LI LK LR LS LT LU LV LY MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT MU MV MW MX MY MZ NA
NC NE NF NG NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE RO RS RU RW
SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ TC TD TF TG TH TJ TK TL TM TN TO
TR TT TV TW TZ UA UG UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT ZA ZM ZW
""".split())

REPORT_KEY_FIELDS = [
    "patient_patientsex",
    "patient_patientonsetage",
    "patient_patientonsetageunit",
    "patient_patientweight",
    "patient_patientagegroup",
    "occurcountry",
    "primarysource_qualification",
    "patient_summary_narrativeincludeclinical",
    "primarysource_literaturereference",
]
DRUG_KEY_FIELDS = [
    "drug_activesubstance_activesubstancename",
    "drug_drugindication",
    "drug_drugdosagetext",
    "drug_drugadministrationroute",
    "drug_drugstartdate",
    "drug_drugenddate",
    "drug_drugcharacterization",
    "drug_actiondrug",
    "drug_openfda_generic_name",
    "drug_openfda_brand_name",
]
DEMOGRAPHIC_FIELDS = ["patient_patientsex", "patient_patientonsetage", "patient_patientweight"]

# Values that are present but carry no information.
PLACEHOLDER_VALUES = {
    "", ".", "-", "--", "---", "/", "0", "00", "000", "?", "??",
    "N/A", "NA", "NAN", "NULL", "NONE", "NIL",
    "UNK", "UNKNOWN", "UNKN", "UNSPECIFIED", "NOT SPECIFIED",
    "NOT PROVIDED", "NOT REPORTED", "NOT AVAILABLE",
    "NOT APPLICABLE", "UNAVAILABLE", "MISSING",
    "NO INFORMATION", "NO DATA", "REDACTED",
}
UNINFORMATIVE_INDICATIONS = {
    "PRODUCT USED FOR UNKNOWN INDICATION",
    "DRUG USE FOR UNKNOWN INDICATION",
    "UNKNOWN INDICATION", "UNKNOWN", "UNSPECIFIED", "NOT PROVIDED",
    "PROPHYLAXIS", "THERAPEUTIC PROCEDURES NEC", "GENERAL DISORDERS",
    "THERAPY", "TREATMENT", "PRODUCT USE",
    "SELF-MEDICATION", "SELF MEDICATION",
}
NON_DRUG_TERMS = {
    "FOOD", "ALCOHOL", "ETHANOL", "BEER", "WINE", "CAFFEINE", "COFFEE", "TEA", "JUICE", "MILK",
    "CHOCOLATE", "GRAPEFRUIT", "HERBAL TEA", "TOBACCO", "CIGARETTE", "NICOTINE GUM",
    "DIETARY SUPPLEMENT", "HERBAL", "HOMEOPATHIC", "PROBIOTIC", "FISH OIL", "OMEGA-3", "OMEGA 3",
    "MELATONIN", "GLUCOSAMINE", "CHONDROITIN", "COENZYME Q10",
    "DEVICE", "CATHETER", "IMPLANT", "STENT", "PACEMAKER", "PROSTHESIS", "DEFIBRILLATOR", "PUMP",
    "INSULIN PUMP",
    "COSMETIC", "SHAMPOO", "LOTION", "CREAM", "SUNSCREEN", "DEODORANT", "SOAP", "TOOTHPASTE",
    "BODY WASH", "PERFUME",
    "WATER", "SALINE", "CONTRAST", "DYE",
}
# The public release replaces every case narrative with this template.
NARRATIVE_TEMPLATE = r"^CASE EVENT DATE\s*:?\s*\d*$"

# Signal criteria of Evans et al. (2001): PRR >= 2, chi-squared >= 4, at least 3 cases.
PRR_MIN, CHI2_MIN, CASES_MIN = 2.0, 4.0, 3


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

    def table(self, df, max_rows=60):
        if len(df) == 0:
            self.parts.append("_(empty)_\n")
            return
        self.parts.append(df.head(max_rows).to_markdown() + "\n")
        if len(df) > max_rows:
            self.parts.append(f"_{len(df) - max_rows} more rows omitted_\n")

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.parts))
        print(f"Report written to {path}")


def load_data(data_dir):
    """Load the report, drug and reaction tables written by prepare_data.py."""
    tables = []
    for name in ("report", "drug", "reaction"):
        files = sorted(glob.glob(os.path.join(data_dir, f"*_{name}.parquet")))
        if not files:
            sys.exit(f"No *_{name}.parquet files found in {data_dir}")
        tables.append(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))
    report, drug, reaction = tables
    reaction = reaction.rename(columns={
        "reaction_reactionmeddrapt": "reactionmeddrapt",
        "reaction_reactionoutcome": "reactionoutcome",
    })
    print(f"{len(report):,} reports, {len(drug):,} drug records, {len(reaction):,} reaction records")
    return report, drug, reaction


def pct(num, denom):
    return "n/a" if denom == 0 else f"{num:,} ({100 * num / denom:.2f}%)"


def describe(s):
    d = pd.to_numeric(s, errors="coerce").describe()
    return ", ".join(f"{k}={d[k]:,.1f}" for k in ["count", "mean", "min", "25%", "50%", "75%", "max"])


def clean(s):
    """Upper-case and strip a text column."""
    return s.astype("string").str.upper().str.strip()


def is_placeholder(s):
    return clean(s).isin(PLACEHOLDER_VALUES)


def valid_country(s):
    """Country codes outside ISO 3166-1 (for example 'EU') are set to missing."""
    s = clean(s)
    return s.where(s.isin(ISO_3166_ALPHA2))


def reporter(report):
    return report["primarysource_qualification"].astype("string").map(QUALIFICATION)


def parse_dates(s):
    """Parse openFDA dates given as YYYYMMDD, YYYYMM or YYYY."""
    s = s.astype("string").str.strip()
    out = pd.to_datetime(s, format="%Y%m%d", errors="coerce")
    for pattern, suffix in ((r"\d{6}", "01"), (r"\d{4}", "0101")):
        mask = out.isna() & s.str.fullmatch(pattern).fillna(False)
        out[mask] = pd.to_datetime(s[mask] + suffix, format="%Y%m%d", errors="coerce")
    return out


def date_precision(s):
    text = s.astype("string").str.strip()
    out = pd.Series("unparseable", index=s.index)
    for pattern, label in ((r"\d{8}", "day"), (r"\d{6}", "month"), (r"\d{4}", "year")):
        out[text.str.fullmatch(pattern).fillna(False)] = label
    out[s.isna()] = "missing"
    return out


def age_in_years(report):
    age = pd.to_numeric(report["patient_patientonsetage"], errors="coerce")
    unit = report["patient_patientonsetageunit"].astype("string")
    # 800 decade, 801 year, 802 month, 803 week, 804 day, 805 hour
    factor = unit.map({"800": 10, "801": 1, "802": 1 / 12, "803": 1 / 52,
                       "804": 1 / 365.25, "805": 1 / 8766})
    return age * pd.to_numeric(factor, errors="coerce")


def suspect_drugs(drug):
    """One row per (report, suspect drug name)."""
    s = drug.loc[drug["drug_drugcharacterization"].astype("string") == "1",
                 ["safetyreportid", "drug_medicinalproduct"]].dropna()
    s = s.assign(name=clean(s["drug_medicinalproduct"]))
    return s[["safetyreportid", "name"]].drop_duplicates()


def prr(drug_ids, reaction_ids, all_ids):
    """Proportional reporting ratio with 95% CI and the Evans et al. (2001) signal criteria."""
    a = len(drug_ids & reaction_ids)
    b = len(drug_ids) - a
    c = len(reaction_ids) - a
    d = len(all_ids) - a - b - c
    out = {"a": a, "b": b, "c": c, "d": d, "PRR": np.nan, "PRR_lower": np.nan,
           "PRR_upper": np.nan, "chi2": np.nan, "signal": False}
    if a == 0 or c == 0 or b + d == 0:
        return out
    value = (a / (a + b)) / (c / (c + d))
    se = np.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    chi2 = stats.chi2_contingency([[a, b], [c, d]], correction=True)[0]
    out.update(PRR=value, PRR_lower=np.exp(np.log(value) - 1.96 * se),
               PRR_upper=np.exp(np.log(value) + 1.96 * se), chi2=chi2,
               signal=bool(value >= PRR_MIN and chi2 >= CHI2_MIN and a >= CASES_MIN))
    return out


def build_index(drug, reaction):
    """Map each reported drug name and each reaction term to the set of reports mentioning it."""
    d = drug[["safetyreportid", "drug_medicinalproduct"]].dropna()
    r = reaction[["safetyreportid", "reactionmeddrapt"]].dropna()
    drugs = d["safetyreportid"].groupby(clean(d["drug_medicinalproduct"])).agg(set).to_dict()
    reactions = r["safetyreportid"].groupby(clean(r["reactionmeddrapt"])).agg(set).to_dict()
    return drugs, reactions


def pair_prr(index, drug_names, reaction_terms, report_ids):
    """PRR of a drug (any listed name) and a reaction (any listed term) within report_ids."""
    drugs, reactions = index
    drug_ids = set().union(*(drugs.get(n, set()) for n in drug_names)) & report_ids
    reaction_ids = set().union(*(reactions.get(t, set()) for t in reaction_terms)) & report_ids
    return {"n_drug": len(drug_ids), **prr(drug_ids, reaction_ids, report_ids)}
