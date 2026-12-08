"""Shared helpers for the ISIC 2020 and NIH ChestX-ray14 analyses."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import norm

ISIC_SITES = {
    "Memorial Sloan Kettering Cancer Center": "MSKCC",
    "The University of Queensland Diamantina Institute, The University of Queensland, Dermatology Research Centre": "UQ",
    "Department of Dermatology, Hospital Clínic de Barcelona": "Barcelona",
    "ViDIR Group, Department of Dermatology, Medical University of Vienna": "ViDIR",
    "Sydney Melanoma Diagnostic Center at Royal Prince Alfred Hospital, Pascale Guitera": "Sydney",
}
INK_BLUE_EXCESS = 25
INK_MIN_AREA = 0.001

CXR_DISEASES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema", "Fibrosis",
                "Hernia", "Infiltration", "Mass", "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax"]
CXR_NO_FINDING = "No Finding"
CXR_COLUMNS = {"OriginalImage[Width": "original_width", "Height]": "original_height",
               "OriginalImagePixelSpacing[x": "pixel_spacing_x", "y]": "pixel_spacing_y",
               "Patient Sex": "Patient Gender"}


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


def wilson_interval(successes, n, confidence=0.95):
    """Wilson score interval for a proportion."""
    z = norm.ppf(1 - (1 - confidence) / 2)
    p = successes / n
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def load_isic_metadata(path):
    md = pd.read_csv(path, low_memory=False)
    md["site"] = md["attribution"].map(lambda a: ISIC_SITES.get(a, str(a)[:30]))
    md["malignant"] = md["diagnosis_1"] == "Malignant"
    return md


def load_cxr_metadata(path):
    df = pd.read_csv(path).rename(columns=CXR_COLUMNS)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df["age"] = pd.to_numeric(df["Patient Age"], errors="coerce")
    df["labels"] = df["Finding Labels"].fillna("").map(lambda s: frozenset(x.strip() for x in s.split("|") if x.strip()))
    return df


def has_label(df, label):
    return df["labels"].map(lambda labels: label in labels)
