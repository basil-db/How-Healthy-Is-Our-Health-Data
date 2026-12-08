"""Per-image measures and ResNet-18 features for the ISIC 2020 images."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from imaging_common import INK_BLUE_EXCESS

ANALYSIS_SIZE = 512
SHARPNESS_CROP = 512
CORNER_SHARE = 0.15
HASH_SIZE = 256
DARK, BRIGHT = 5, 250
RESNET_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EXTENSIONS = (".jpg", ".JPG", ".jpeg", ".png")


def find_image(image_dir, isic_id):
    return next((image_dir / f"{isic_id}{ext}" for ext in EXTENSIONS if (image_dir / f"{isic_id}{ext}").exists()), None)


def measures(img):
    """Measures of one BGR image; all but sharpness and the hash use a copy with longest side 512."""
    h, w = img.shape[:2]
    out = {"width": w, "height": h,
           "md5": hashlib.md5(cv2.resize(img, (HASH_SIZE, HASH_SIZE), interpolation=cv2.INTER_AREA).tobytes()).hexdigest()}
    out["laplacian_var"] = np.nan
    if min(h, w) >= SHARPNESS_CROP:
        y, x, half = h // 2, w // 2, SHARPNESS_CROP // 2
        crop = cv2.cvtColor(img[y - half:y + half, x - half:x + half], cv2.COLOR_BGR2GRAY)
        out["laplacian_var"] = float(cv2.Laplacian(crop, cv2.CV_64F).var())

    if max(h, w) > ANALYSIS_SIZE:
        scale = ANALYSIS_SIZE / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out["brightness"] = float(gray.mean())
    out["shadow_share"] = float((gray < DARK).mean())
    out["highlight_share"] = float((gray > BRIGHT).mean())
    b, g, r = (img[:, :, i].astype(np.float32) for i in range(3))
    out["ink_share"] = float((b - np.maximum(r, g) > INK_BLUE_EXCESS).mean())

    ch, cw = int(h * CORNER_SHARE), int(w * CORNER_SHARE)
    corners = np.concatenate([c.reshape(-1, 3) for c in (img[:ch, :cw], img[:ch, -cw:], img[-ch:, :cw], img[-ch:, -cw:])])
    for i, channel in enumerate("bgr"):
        out[f"corner_mean_{channel}"] = float(corners[:, i].mean())
        out[f"corner_std_{channel}"] = float(corners[:, i].std())
    out["corner_brightness_mean"], out["corner_brightness_std"] = float(corners.mean()), float(corners.std())
    return out


def resnet_input(img):
    """Centre-crop to a square, resize to 224 and apply the ImageNet normalisation."""
    h, w = img.shape[:2]
    s = min(h, w)
    img = img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    img = cv2.cvtColor(cv2.resize(img, (RESNET_SIZE, RESNET_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return ((img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


def resnet18():
    import torch
    from torchvision.models import ResNet18_Weights, resnet18 as build

    model = build(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model.eval()

    def embed(batch):
        with torch.no_grad():
            return model(torch.from_numpy(np.stack(batch))).numpy()

    return embed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata", required=True, help="ISIC 2020 metadata CSV")
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--out-dir", default="data/isic_derived")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--skip-resnet", action="store_true", help="only write the per-image measures")
    args = ap.parse_args()

    ids = pd.read_csv(args.metadata, low_memory=False)["isic_id"].tolist()
    image_dir, out_dir = Path(args.image_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    embed = None if args.skip_resnet else resnet18()

    rows, features, feature_ids, batch, batch_ids = [], [], [], [], []
    for n, isic_id in enumerate(ids, 1):
        path = find_image(image_dir, isic_id)
        img = cv2.imread(str(path), cv2.IMREAD_COLOR) if path else None
        if img is None:
            rows.append({"isic_id": isic_id, "readable": False})
        else:
            rows.append({"isic_id": isic_id, "readable": True, **measures(img)})
            if embed:
                batch.append(resnet_input(img))
                batch_ids.append(isic_id)
        if embed and batch and (len(batch) == args.batch_size or n == len(ids)):
            features.append(embed(batch))
            feature_ids += batch_ids
            batch, batch_ids = [], []
        if n % 1000 == 0:
            print(f"{n:,} of {len(ids):,}")

    pd.DataFrame(rows).to_csv(out_dir / "isic_image_measures.csv", index=False)
    if embed:
        np.savez_compressed(out_dir / "isic_resnet18.npz", features=np.concatenate(features).astype(np.float32),
                            isic_ids=np.array(feature_ids, dtype=object))
    print(f"Written to {out_dir}")


if __name__ == "__main__":
    main()
