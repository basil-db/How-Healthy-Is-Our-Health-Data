"""Stage 1: data quality audit of the ISIC 2020 metadata and images."""

from __future__ import annotations

import argparse

import pandas as pd

from imaging_common import Report, load_isic_metadata, pct

ID_PATTERN = r"ISIC_\d{7}"
VOCABULARIES = {
    "sex": {"male", "female"},
    "diagnosis_1": {"Benign", "Malignant", "Indeterminate"},
    "diagnosis_confirm_type": {"histopathology", "serial imaging showing no change", "single image expert consensus"},
    "anatom_site_general": {"anterior torso", "posterior torso", "lateral torso", "upper extremity", "lower extremity",
                            "head/neck", "palms/soles", "oral/genital"},
    "fitzpatrick_skin_type": {"I", "II", "III", "IV", "V", "VI"},
}
SITE_FIELDS = ["age_approx", "sex", "anatom_site_general", "fitzpatrick_skin_type", "diagnosis_2", "acquisition_day"]
NEAR_BLACK, NEAR_WHITE = 10, 245
CLIPPED_SHARE = 0.05
LOW_LAPLACIAN_VAR = 15


def conformance(rep, md, images):
    rep.h2("Conformance")
    rep.stat("Images in metadata", f"{len(md):,}")
    rep.stat("`isic_id` not matching `ISIC_` plus seven digits", int((~md["isic_id"].astype(str).str.fullmatch(ID_PATTERN)).sum()))
    for field, valid in VOCABULARIES.items():
        values = md[field].dropna().astype(str).str.strip()
        rep.stat(f"`{field}` values outside the vocabulary", values[~values.isin(valid)].value_counts().to_dict() or "none")
    age = pd.to_numeric(md["age_approx"], errors="coerce")
    rep.stat("`age_approx` not a multiple of 5", int((age.dropna() % 5 != 0).sum()))
    rep.stat("`age_approx` equal to 0", int((age == 0).sum()))
    rep.stat("Image files missing or unreadable", pct(int((~images["readable"]).sum()), len(images)))
    both = md.merge(images[images["readable"]], on="isic_id")
    mismatch = (both["pixels_x"] != both["width"]) | (both["pixels_y"] != both["height"])
    rep.stat("Image size differing from `pixels_x`, `pixels_y`", pct(int(mismatch.sum()), len(both)))


def completeness(rep, md):
    rep.h2("Completeness")
    missing = md.drop(columns=["site", "malignant"]).isna().mean().mul(100).round(1).rename("% missing")
    rep.text("Missing values per metadata field:")
    rep.table(missing[missing > 0].sort_values().to_frame())
    rep.text("Missing values by contributing site (%):")
    rep.table(md[SITE_FIELDS].isna().groupby(md["site"]).mean().mul(100).round(1))


def consistency(rep, md):
    rep.h2("Consistency")
    rep.stat("Patients with more than one recorded sex", int((md.groupby("patient_id")["sex"].nunique() > 1).sum()))
    rep.stat("Lesions assigned to more than one patient", int((md.groupby("lesion_id")["patient_id"].nunique() > 1).sum()))
    per_lesion = md.groupby("lesion_id").agg(images=("isic_id", "size"), diagnoses=("diagnosis_1", "nunique"))
    repeated = per_lesion[per_lesion["images"] > 1]
    rep.stat("Lesions with several images and more than one `diagnosis_1`", pct(int((repeated["diagnoses"] > 1).sum()), len(repeated)))
    ages = md.groupby("patient_id")["age_approx"].agg(["min", "max"])
    rep.stat("Patients with age 0 and a non-zero age", int(((ages["min"] == 0) & (ages["max"] > 0)).sum()))

    resolution = md["pixels_x"].astype("Int64").astype(str) + " x " + md["pixels_y"].astype("Int64").astype(str)
    megapixels = md["pixels_x"] * md["pixels_y"] / 1e6
    table = pd.DataFrame({"images": md.groupby("site").size(), "distinct resolutions": resolution.groupby(md["site"]).nunique(),
                          "most common": resolution.groupby(md["site"]).agg(lambda r: r.mode().iloc[0]),
                          "median megapixels": megapixels.groupby(md["site"]).median().round(2)})
    rep.text("Image resolution by contributing site:")
    rep.table(table)
    rep.text("Most common resolutions overall:")
    rep.table(resolution.value_counts().head(5).rename("images").rename_axis("resolution").to_frame())


def plausibility(rep, images):
    rep.h2("Plausibility")
    ok = images[images["readable"]]
    rep.stat(f"Mean grey level below {NEAR_BLACK} or above {NEAR_WHITE}",
             f"{int((ok['brightness'] < NEAR_BLACK).sum())} and {int((ok['brightness'] > NEAR_WHITE).sum())}")
    rep.stat(f"More than {100 * CLIPPED_SHARE:.0f}% of pixels near black", pct(int((ok["shadow_share"] > CLIPPED_SHARE).sum()), len(ok)))
    rep.stat(f"More than {100 * CLIPPED_SHARE:.0f}% of pixels near white", pct(int((ok["highlight_share"] > CLIPPED_SHARE).sum()), len(ok)))
    rep.stat(f"Laplacian variance below {LOW_LAPLACIAN_VAR} (central 512 x 512 crop)",
             pct(int((ok["laplacian_var"] < LOW_LAPLACIAN_VAR).sum()), int(ok["laplacian_var"].notna().sum())))
    rep.text("Laplacian variance:")
    rep.table(ok["laplacian_var"].describe(percentiles=[0.01, 0.05, 0.5, 0.95]).round(1).to_frame())


def uniqueness(rep, md, images):
    rep.h2("Uniqueness")
    rep.stat("Duplicate `isic_id`", int(md["isic_id"].duplicated().sum()))
    hashed = images[images["readable"]].merge(md[["isic_id", "patient_id", "lesion_id", "diagnosis_1", "site"]], on="isic_id")
    hashed = hashed[hashed.duplicated("md5", keep=False)]
    pairs = hashed.merge(hashed, on="md5", suffixes=("_a", "_b"))
    pairs = pairs[pairs["isic_id_a"] < pairs["isic_id_b"]]
    rep.text("Pairs of images with identical pixels after resizing to 256 x 256:")
    rep.stat("Pairs", len(pairs))
    rep.stat("Same patient", int((pairs["patient_id_a"] == pairs["patient_id_b"]).sum()))
    rep.stat("Same lesion", int((pairs["lesion_id_a"] == pairs["lesion_id_b"]).sum()))
    conflicting = pairs[pairs["diagnosis_1_a"] != pairs["diagnosis_1_b"]]
    rep.stat("Different `diagnosis_1`", len(conflicting))
    rep.table(conflicting[["isic_id_a", "isic_id_b", "diagnosis_1_a", "diagnosis_1_b", "site_a", "site_b"]], index=False)


def representativeness(rep, md):
    rep.h2("Representativeness")
    for field in ["site", "sex", "anatom_site_general", "fitzpatrick_skin_type"]:
        counts = md[field].value_counts(dropna=False).rename("images").to_frame()
        counts["%"] = (100 * counts["images"] / len(md)).round(2)
        rep.table(counts)
    malignant = md[md["malignant"]]
    levels = [c for c in ["diagnosis_2", "diagnosis_3", "diagnosis_4", "diagnosis_5"] if c in md.columns]
    rep.text("Diagnosis detail recorded for malignant images:")
    rep.table(malignant[levels].fillna("(missing)").value_counts().rename("images").reset_index(), index=False)


def informativeness(rep, md):
    rep.h2("Informativeness")
    rep.text("Diagnosis by confirmation method:")
    rep.table(pd.crosstab(md["diagnosis_confirm_type"].fillna("(missing)"), md["diagnosis_1"].fillna("(missing)"), margins=True))
    per_patient = md.groupby("patient_id").size()
    rep.stat("Patients", f"{len(per_patient):,}")
    rep.stat("Images per patient", f"median {per_patient.median():.0f}, maximum {per_patient.max()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata", required=True, help="ISIC 2020 metadata CSV")
    ap.add_argument("--measures", required=True, help="isic_image_measures.csv from isic_prepare.py")
    ap.add_argument("--out", default="reports/isic_stage1_audit.md")
    args = ap.parse_args()

    md, images = load_isic_metadata(args.metadata), pd.read_csv(args.measures)
    rep = Report()
    rep.h1("Stage 1: audit of ISIC 2020")
    conformance(rep, md, images)
    completeness(rep, md)
    consistency(rep, md)
    plausibility(rep, images)
    uniqueness(rep, md, images)
    representativeness(rep, md)
    informativeness(rep, md)
    rep.save(args.out)


if __name__ == "__main__":
    main()
