# Automated Segmentation of MRI-Visible Ductal Carcinoma in Situ Using SAM 2.1 and Iterative Model-Assisted Annotation

Code accompanying the manuscript:

> **Automated Segmentation of MRI-Visible Ductal Carcinoma in Situ Using SAM 2.1 and Iterative Model-Assisted Annotation: A Two-Center Study**

This repository contains the code for data preprocessing, model training, inference, and segmentation evaluation for DCIS lesion segmentation on breast MRI with a SAM 2.1-L-based model.

<!-- TODO: after the Zenodo release, add the DOI badge here:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

## Overview

- **Model.** SAM 2.1-L (Hiera-Large backbone) fine-tuned for early postcontrast subtraction breast MRI. Lightweight adapters are added to the image encoder, and most pretrained parameters are frozen.
- **Automatic prompt generation.** Prompt embeddings are generated from the image embeddings by the network itself. No bounding box, point prompt, or other manual prompt is used for training or inference.
- **2D slice-wise processing.** Volumes are converted to 2D slices for training. At inference, each slice is segmented and the predictions are stacked back into a 3D volume for lesion-level evaluation.
- **Iterative model-assisted annotation.** Across four stages, a model generated draft masks for predefined batches of new cases, experts corrected them, and the corrected cases were added to the training data before retraining. The same training code is used at every stage with the updated training set.
- **Comparator.** nnU-Net v2 (3D full-resolution configuration) with its default pipeline.

## Repository structure

```text
.
├── preprocess.py      # NIfTI volumes -> normalized 2D PNG slices and binary masks
├── train.py           # SAM 2.1-L fine-tuning
├── infer.py           # Slice-wise inference and 3D reconstruction
├── evaluate.py        # DSC and Jaccard index for NIfTI predictions
├── compute_dsc.py     # Lesion-level Dice similarity coefficient (DSC)
├── compute_hd95.py    # Lesion-level 95th percentile Hausdorff distance (HD95, mm)
├── statistical_analysis.py  # Statistical tests and confidence intervals
├── core/
│   ├── HiSAM/         # Model: adapted image encoder, prompt generation, mask decoder
│   ├── sam2/          # SAM 2 / SAM 2.1 model code and configs
│   ├── datasets.py    # Data augmentation
│   ├── evaluators.py
│   ├── networks.py
│   └── utils.py       # Losses and evaluation helpers
└── requirements.txt
```

The folders `data/`, `weights/`, and `experiments/` are created locally and are not part of the repository.

## Requirements

- Python 3.10 or later
- PyTorch 2.2.0
- A CUDA-capable GPU

```bash
pip install -r requirements.txt
```

Download the pretrained SAM 2.1 Hiera-Large checkpoint from the [SAM 2 repository](https://github.com/facebookresearch/sam2) and place it at `weights/sam2.1_hiera_l.pt`.

## Usage

Paths are relative to the repository root. Several scripts take the dataset name or directories from variables at the top of the script; set them before running.

### 1. Preprocessing

`preprocess.py` reads NIfTI volumes from `./data/<dataset>/images/` and masks from `./data/<dataset>/labels/`, rescales voxel intensities to 0-255 using the volume-wise minimum and maximum, binarizes the masks, and writes 2D PNG slices to `./data/<domain>/image/` and `./data/<domain>/mask/`. Set `dataset` and `domain` at the top of the script.

```bash
python preprocess.py
```

### 2. Training

```bash
accelerate launch train.py --batch_size <N> --epoch <N> --val_freq <N> --adapter
```

- The model reported in the manuscript was trained with adapters only (`--adapter`); the optional `--lora` flag was not used.
- Training slices are read from `./data/train/`. In each epoch, lesion-containing and non-lesion slices are sampled at a 1:1 ratio.
- Augmentation: color jitter (brightness, contrast, saturation ±0.7; hue ±0.5), random rotation (-180° to +180°), and large-scale jitter (scale 0.5-2.0 with cropping or padding to 1024 × 1024).
- Optimizer: AdamW (learning rate 1e-4; betas 0.9, 0.999), gradient clipping (L2 norm 1.0).
- Loss: 20 × focal loss + Dice loss + IoU-MSE loss.
- Every `--val_freq` steps the model is evaluated on the slices in `./data/train_random/` (see `train.py`). Checkpoints are saved to `./experiments/SAM2.1/` as `last.pth` and `best.pth`.

### 3. Inference

`infer.py` reads volumes from `./data/<dataset>/imagesTr/`, loads `./experiments/SAM2.1/best.pth`, segments every slice, and writes the 3D prediction to `./data/<dataset>/masks_<model_tag>/` with the geometry of the input image. Set the dataset name at the bottom of the script.

```bash
python infer.py
```

### 4. Evaluation

Segmentation performance is reported as the Dice similarity coefficient (DSC) and the 95th percentile Hausdorff distance (HD95). Both are calculated per lesion by comparing the raw model prediction, before any manual correction, with the manually delineated reference mask.

- `compute_dsc.py`: DSC between reference masks (NRRD) and predictions (NIfTI).
- `compute_hd95.py`: HD95 in millimeters, calculated as the 95th percentile of the pooled bidirectional Euclidean distances between the predicted and reference mask surfaces, using the case-specific voxel spacing read from the reference mask metadata.
- `evaluate.py`: DSC and Jaccard index for predictions and reference masks stored as NIfTI.

Set `gt_dir` and `pred_dir` in `compute_dsc.py` and `compute_hd95.py`, then run:

```bash
python compute_dsc.py
python compute_hd95.py
```

Results are written to Excel files in the working directory.

### 5. nnU-Net v2 baseline

nnU-Net v2 was run with its default pipeline; see the [nnU-Net repository](https://github.com/MIC-DKFZ/nnUNet) for installation and dataset format.

```bash
nnUNetv2_plan_and_preprocess -d <DATASET_ID> --verify_dataset_integrity
nnUNetv2_train <DATASET_ID> 3d_fullres <FOLD>
nnUNetv2_predict -i <INPUT_DIR> -o <OUTPUT_DIR> -d <DATASET_ID> -c 3d_fullres
```

### 6. Statistical analysis

`statistical_analysis.py` runs the statistical tests on per-lesion results (CSV or Excel). All tests are two-sided.

```bash
# Segmentation performance: one row per lesion, model, and stage with columns
# institution, lesion_id, model, stage, dsc, hd95, and one column per subgroup variable
python statistical_analysis.py segmentation --input per_lesion_metrics.csv \
    --subgroups lesion_type lesion_size bpe hr_status her2_status invasive_upgrade

# Annotation time: one row per lesion with columns (seconds)
# marking_s, manual_delineation_s, model_processing_s, human_correction_s
python statistical_analysis.py time --input annotation_time.csv
```

- Stages 1-3 vs stage 4 within each model and institution: Wilcoxon signed-rank test with Bonferroni correction (P < 0.017).
- SAM 2.1-L vs nnU-Net v2 at stage 4 on the same test lesions: Wilcoxon signed-rank test.
- Two subgroups within each model and institution: Mann-Whitney U test.
- Total annotation time, manual vs model-assisted workflow on the same lesions: Wilcoxon signed-rank test.
- Normality: Shapiro-Wilk test. 95% confidence intervals of the mean: normal approximation (default) or percentile bootstrap with 10,000 resamples (`--ci bootstrap`).

Result tables are written to `./stats_results/`.

## Data availability

No patient data, images, segmentation masks, or trained weights are included in this repository. The datasets used in the study are available from the corresponding author of the manuscript on reasonable request.

## Third-party code

`core/sam2/` contains code from [SAM 2](https://github.com/facebookresearch/sam2) (Meta Platforms, Inc.), with the original file headers retained. The code also depends on the packages listed in `requirements.txt`.

<!-- TODO: add a LICENSE file and a License section once the license has been agreed with all code owners. -->

## Citation

If you use this code, please cite the manuscript and this repository (see `CITATION.cff`).
