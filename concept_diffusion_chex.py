#!/usr/bin/env python
"""Compute Concept Activation Vector (CAV) for chest X-ray pathologies in Stable-Diffusion VAE latent space.

This script leverages the CheXpert dataset (or a compatible CSV + image root) via
`CheX_Dataset` defined in `dataset.py`.  For a user-selected pathology (e.g.,
"Pneumothorax"), it encodes positive and negative samples through a pretrained
VAE and trains a logistic-regression separator; the resulting weight vector is
stored as the CAV.

Example usage
-------------
python concept-diffusion-chex.py \
    --vae_model stabilityai/sd-vae-ft-mse \
    --img_root /path/to/CheXpert-v1.0-small \
    --csv_path /path/to/chexpert_train.csv.gz \
    --pathology Cardiomegaly \
    --output cav_cardiomegaly.npy

Dependencies
------------
• diffusers     (for `AutoencoderKL`)
• torch, torchvision
• scikit-learn
• torchxrayvision (for X-ray-specific transforms)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

# X-ray-specific transforms
import torchxrayvision as xrv
from diffusers import AutoencoderKL
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

# Local import (CheX_Dataset)
from dataset import CheX_Dataset

# -----------------------------------------------------------------------------
# Image transform utilities
# -----------------------------------------------------------------------------


class XRAYPreprocess:
    """Prepare CheXpert grayscale image for VAE.

    Steps:
    1. Ensure tensor shape (C,H,W) where C=1.
    2. Center crop
    3. Resize to img_size using bilinear (torchxrayvision helper)
    4. Repeat to 3 channels
    5. Scale pixel values from [0,255] or [0,1] to [-1,1]
    """

    def __init__(self, img_size: int):
        self.center_crop = xrv.datasets.XRayCenterCrop()
        self.resizer = xrv.datasets.XRayResizer(img_size)

    def __call__(self, img):
        """Convert an image from CheXpert (H×W numpy uint8) to 3×S×S torch tensor [-1,1]."""

        # Ensure numpy array float32
        if isinstance(img, torch.Tensor):
            img = img.cpu().numpy()

        if img.ndim == 2:  # H×W
            img = img[None, ...]  # add channel => 1×H×W
        elif img.ndim == 3:
            if img.shape[0] in (1, 3):
                pass  # already channel-first
            else:
                # assume H×W×C, move channel first
                img = np.transpose(img, (2, 0, 1))

        img = img.astype(np.float32)

        img = self.center_crop(img)  # numpy array 1×h×w
        img = self.resizer(img)  # numpy array 1×S×S, values 0–1

        # Convert to torch tensor
        img_t = torch.from_numpy(img)

        # repeat to 3 channels if needed
        if img_t.shape[0] == 1:
            img_t = img_t.repeat(3, 1, 1)

        # Scale to [-1,1]
        img_t = (img_t - 127.5) / 127.5

        return img_t


# -----------------------------------------------------------------------------
# Dataloader construction
# -----------------------------------------------------------------------------


def build_chex_dataloaders(
    img_root: str,
    csv_path: str,
    pathology: str,
    batch_size: int,
    img_size: int,
    views: List[str],
    max_samples: int | None = None,
) -> Tuple[DataLoader, DataLoader]:
    """Return (concept_loader, random_loader) for CheXpert pathology."""

    preprocess = XRAYPreprocess(img_size)

    chex_ds = CheX_Dataset(
        imgpath=img_root,
        csvpath=csv_path,
        views=views,
        transform=None,  # we handle transforms ourselves
        data_aug=None,
    )

    if pathology not in chex_ds.pathologies:
        raise ValueError(
            f"Pathology '{pathology}' not found. Available: {chex_ds.pathologies}"
        )

    p_idx = chex_ds.pathologies.index(pathology)
    labels = chex_ds.labels  # shape (N, P)

    pos_indices = np.where(labels[:, p_idx] == 1)[0]
    neg_indices = np.where(labels[:, p_idx] == 0)[0]

    if max_samples is not None:
        rng = np.random.default_rng(0)
        rng.shuffle(pos_indices)
        rng.shuffle(neg_indices)
        pos_indices = pos_indices[:max_samples]
        neg_indices = neg_indices[:max_samples]

    class TransformedSubset(torch.utils.data.Dataset):
        def __init__(self, base: CheX_Dataset, indices: List[int]):
            self.base = base
            self.indices = indices
            self.tfm = preprocess

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, idx):
            sample = self.base[self.indices[idx]]
            img = sample["img"]  # numpy array H×W
            img_t = self.tfm(img)  # 3×H×W tensor in [-1,1]
            return img_t

    pos_ds = TransformedSubset(chex_ds, pos_indices)
    neg_ds = TransformedSubset(chex_ds, neg_indices)

    pos_loader = DataLoader(
        pos_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
    )
    neg_loader = DataLoader(
        neg_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
    )

    return pos_loader, neg_loader


# -----------------------------------------------------------------------------
# Latent extraction & CAV
# -----------------------------------------------------------------------------


def extract_latents(
    vae: AutoencoderKL,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Encode X-ray images to flattened VAE mean latents."""
    vae.eval()
    latents_list: List[np.ndarray] = []
    with torch.no_grad():
        for imgs in loader:  # imgs: tensor B×3×H×W
            imgs = imgs.to(device, non_blocking=True)
            posterior = vae.encode(imgs).latent_dist
            latents = posterior.mean.flatten(start_dim=1).cpu().numpy()
            latents_list.append(latents)
    return np.concatenate(latents_list, axis=0)


def compute_cav(
    concept_latents: np.ndarray, random_latents: np.ndarray
) -> dict[str, np.ndarray]:
    X = np.vstack([concept_latents, random_latents])
    y = np.hstack(
        [
            np.ones(len(concept_latents), dtype=int),
            np.zeros(len(random_latents), dtype=int),
        ]
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clf = LogisticRegression(penalty="l2", solver="lbfgs", max_iter=1000, n_jobs=-1)
    clf.fit(X_scaled, y)

    cav = clf.coef_.astype(np.float32).squeeze()
    return {
        "cav": cav,
        "mean": scaler.mean_.astype(np.float32),
        "scale": scaler.scale_.astype(np.float32),
    }


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def parse_args():
    ap = argparse.ArgumentParser(
        description="Compute CAV from CheXpert using VAE latent space"
    )
    ap.add_argument(
        "--vae_model",
        default="stable-diffusion-v1-5/stable-diffusion-v1-5",
        required=False,
        help="Model ID or path of pretrained VAE (Stable-Diffusion style)",
    )
    ap.add_argument(
        "--img_root",
        default="/mnt/data/CheXpert_old/CheXpert-v1.0",
        required=False,
        help="Root directory of CheXpert images (e.g., CheXpert-v1.0-small)",
    )
    ap.add_argument(
        "--csv_path",
        default="/mnt/data/CheXpert_old/train.csv",
        required=False,
        help="Path to CheXpert CSV file (train, valid, etc.)",
    )
    ap.add_argument(
        "--pathology", default="Cardiomegaly", help="Pathology to treat as concept"
    )
    ap.add_argument("--output", required=True, help="Destination .npy file for CAV")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--img_size", type=int, default=512)
    ap.add_argument(
        "--views",
        nargs="*",
        default=["PA", "AP"],
        help="List of study views to include (e.g., PA, AP, L)",
    )
    ap.add_argument(
        "--max_samples", type=int, help="Optional cap on positive/negative samples"
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    print("Loading VAE …")
    vae = AutoencoderKL.from_pretrained(args.vae_model, subfolder="vae").to(device)

    print("Preparing CheXpert dataloaders …")
    pos_loader, neg_loader = build_chex_dataloaders(
        img_root=args.img_root,
        csv_path=args.csv_path,
        pathology=args.pathology,
        batch_size=args.batch_size,
        img_size=args.img_size,
        views=args.views,
        max_samples=args.max_samples,
    )
    print(f"Positives: {len(pos_loader.dataset)}  Negatives: {len(neg_loader.dataset)}")

    print("Extracting latents for positives …")
    pos_latents = extract_latents(vae, pos_loader, device)
    print("Extracting latents for negatives …")
    neg_latents = extract_latents(vae, neg_loader, device)

    print("Training logistic regression to obtain CAV …")
    cav_meta = compute_cav(pos_latents, neg_latents)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, cav_meta)
    print(f"Saved CAV to {output_path}")


if __name__ == "__main__":
    main()
