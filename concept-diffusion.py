#!/usr/bin/env python
"""Compute Concept Activation Vector (CAV) in Stable-Diffusion VAE latent space.

This script builds a linear classifier that separates a *concept set* (images
exhibiting the concept) from a *random/background set*.  The classifier's weight
vector is saved as the CAV.

Example usage
-------------
python concept-diffusion.py \
    --vae_model stabilityai/sd-vae-ft-mse \
    --concept_dir /path/to/striped_images \
    --random_dir  /path/to/random_images \
    --output cav_striped.npy

Requirements
------------
• diffusers >= 0.25  (for `AutoencoderKL`)
• torch            
• torchvision
• scikit-learn
"""

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from diffusers import AutoencoderKL
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from datasets import load_dataset

dataset_name = "tpremoli/CelebA-attrs"

# -----------------------------------------------------------------------------
# CelebA utilities
# -----------------------------------------------------------------------------


def build_celeba_dataloaders(
    attribute: str,
    batch_size: int,
    img_size: int,
    max_samples: int | None = None,
) -> Tuple[DataLoader, DataLoader]:
    """Return (concept_loader, random_loader) for CelebA based on a binary attribute.

    Parameters
    ----------
    root: str
        Directory where the CelebA dataset is/will be stored.
    attribute: str
        Name of the CelebA attribute to use as the concept (e.g., "Smiling").
    batch_size: int
        Minibatch size.
    img_size: int
        Resize/Crop size for images.
    max_samples: int | None
        If given, randomly subsample each set to at most this many samples.
    """
    tfms = transforms.Compose(
        [
            transforms.Resize(
                img_size, interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )

    celeba = load_dataset(dataset_name, split="train")

    concept_subset = celeba.filter(lambda x: x[attribute] == 1).with_format("torch")
    random_subset = celeba.filter(lambda x: x[attribute] != 1).with_format("torch")

    concept_loader = DataLoader(
        concept_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    random_loader = DataLoader(
        random_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    return concept_loader, random_loader


# -----------------------------------------------------------------------------
# Feature extraction
# -----------------------------------------------------------------------------


def extract_latents(
    vae: AutoencoderKL, loader: DataLoader, device: torch.device
) -> np.ndarray:
    """Encode images to VAE latent representations and flatten to 1-D vectors."""
    latents_list: List[np.ndarray] = []
    vae.eval()
    with torch.no_grad():
        for sample in loader:  # target labels are ignored
            imgs = sample["image"]
            imgs = (imgs / 255) - 1
            imgs = imgs.to(device, non_blocking=True)
            posterior = vae.encode(imgs).latent_dist  # DiagonalGaussianDistribution
            latents = posterior.mean  # deterministic
            latents = latents.flatten(start_dim=1).cpu().numpy()
            latents_list.append(latents)
    return np.concatenate(latents_list, axis=0)


# -----------------------------------------------------------------------------
# CAV computation
# -----------------------------------------------------------------------------


def compute_cav(concept_latents: np.ndarray, random_latents: np.ndarray) -> np.ndarray:
    """Train logistic regression; return the weight vector (CAV)."""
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

    cav = clf.coef_.astype(np.float32).squeeze()  # shape (D,)
    # Store scaler parameters alongside to facilitate future use
    cav_meta = {
        "cav": cav,
        "mean": scaler.mean_.astype(np.float32),
        "scale": scaler.scale_.astype(np.float32),
    }
    return cav_meta


# -----------------------------------------------------------------------------
# Main CLI
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Compute CAV using pretrained VAE latent space"
    )
    ap.add_argument(
        "--vae_model", required=True, help="Model ID or local path of pretrained VAE"
    )
    ap.add_argument(
        "--output",
        required=True,
        help="Path to .npy file where the CAV dict will be saved",
    )
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument(
        "--img_size", type=int, default=512, help="Input resolution expected by the VAE"
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # CelebA specific
    ap.add_argument(
        "--celeba_root",
        help="If set, load CelebA dataset from this root instead of concept/random directories",
    )
    ap.add_argument(
        "--attribute", default="Smiling", help="CelebA attribute to use as concept"
    )
    ap.add_argument(
        "--max_samples",
        type=int,
        help="Optional maximum number of samples per class for CelebA",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    device = torch.device(args.device)
    vae = AutoencoderKL.from_pretrained(args.vae_model, subfolder="vae").to(device)

    concept_loader, random_loader = build_celeba_dataloaders(
        attribute=args.attribute,
        batch_size=args.batch_size,
        img_size=args.img_size,
        max_samples=args.max_samples,
    )
    print(
        f"Loaded CelebA attribute '{args.attribute}' -> positives: {len(concept_loader.dataset)}, negatives: {len(random_loader.dataset)}"
    )

    print("Extracting concept latents…")
    concept_latents = extract_latents(vae, concept_loader, device)
    print(f"Concept samples: {len(concept_latents)}")

    print("Extracting random/background latents…")
    random_latents = extract_latents(vae, random_loader, device)
    print(f"Random samples: {len(random_latents)}")

    print("Training linear classifier to obtain CAV…")
    cav_meta = compute_cav(concept_latents, random_latents)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, cav_meta)
    print(f"Saved CAV to {output_path} (contains keys: 'cav', 'mean', 'scale')")


if __name__ == "__main__":
    main()
