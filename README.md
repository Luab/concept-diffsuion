# Concept Diffusion

Concept Activation Vectors (CAVs) for Stable Diffusion VAE latent space manipulation.

This project extracts concept vectors from medical and facial image datasets, enabling interpretable control over latent representations through linear classifiers trained in VAE latent space.

## Features

- **Medical imaging**: Extract pathology concepts from CheXpert chest X-rays (Cardiomegaly, Pneumothorax, etc.)
- **Facial attributes**: Extract facial concepts from CelebA (Smiling, etc.)
- **Latent manipulation**: Apply concept vectors to modify images in latent space

## Methodology

1. Encode positive and negative concept examples using Stable Diffusion VAE
2. Train logistic regression classifier to separate concept/non-concept latents
3. Extract classifier weights as Concept Activation Vector (CAV)
4. Apply CAV to manipulate latent representations

## Requirements

```bash
pip install -r requirements.txt
```

Dependencies: `torch`, `torchvision`, `diffusers`, `scikit-learn`, `datasets`, `torchxrayvision`

## Usage

### CheXpert (Medical)

Compute CAV for chest X-ray pathologies:

```bash
python concept_diffusion_chex.py \
    --vae_model stable-diffusion-v1-5/stable-diffusion-v1-5 \
    --img_root /path/to/CheXpert-v1.0 \
    --csv_path /path/to/train.csv \
    --pathology Cardiomegaly \
    --output cav_cardiomegaly.npy
```

**Supported pathologies**: Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, Enlarged Cardiomediastinum, Fracture, Lung Lesion, Lung Opacity, Pneumonia, Pneumothorax, Pleural Other, Support Devices

### CelebA (Faces)

Compute CAV for facial attributes:

```bash
python concept-diffusion.py \
    --vae_model stable-diffusion-v1-5/stable-diffusion-v1-5 \
    --attribute Smiling \
    --output concept_smiling.npy
```

## Output Format

CAV files are numpy dictionaries containing:
- `cav`: Concept activation vector (weight vector)
- `mean`: StandardScaler mean for normalization
- `scale`: StandardScaler scale for normalization

## Notebook

`check_cavs.ipynb` provides interactive visualization of CAV effects on images.

## References

**CheXpert Dataset**:
```
Irvin et al. "CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison"
https://arxiv.org/abs/1901.07031
```

**Concept Activation Vectors**:
```
Kim et al. "Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV)"
```

