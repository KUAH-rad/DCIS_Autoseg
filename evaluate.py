"""Calculate DSC and Jaccard for NIfTI masks paired by lesion ID.

Use compute_hd95.py for HD95 in millimeters.
"""

import os
import SimpleITK as sitk
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

NIFTI_EXTENSIONS = ('.nii.gz', '.nii')


def load_nifti_image(path):
    image = sitk.ReadImage(str(path))
    return (sitk.GetArrayFromImage(image) > 0).astype(np.uint8)


def index_nifti_by_lesion(directory):
    """Index NIfTI filenames by lesion ID, handling nnU-Net's _0000 suffix."""
    images = {}
    for path in Path(directory).iterdir():
        if not path.is_file():
            continue
        extension = next((suffix for suffix in NIFTI_EXTENSIONS
                          if path.name.lower().endswith(suffix)), None)
        if extension is None:
            continue
        lesion_id = path.name[:-len(extension)].removesuffix('_0000')
        if not lesion_id or lesion_id in images:
            raise ValueError(f'{directory}: empty or duplicate lesion ID {lesion_id!r}')
        images[lesion_id] = path
    if not images:
        raise ValueError(f'{directory}: no NIfTI masks found')
    return images


def compute_dice_jaccard(pred, gt, smooth=1e-5):
    intersection = np.sum(pred * gt)
    union = np.sum(pred) + np.sum(gt)
    if union and not np.any(pred):
        return 0.0, 0.0

    dice = (2. * intersection + smooth) / (union + smooth)

    jaccard_union = np.sum(np.logical_or(pred, gt))
    jaccard = (intersection + smooth) / (jaccard_union + smooth)

    return dice, jaccard

def evaluate_model(dataset, model, results, file_dict=None):
    gt_dir = f'./data/{dataset}/Tr_labels'
    pred_dir = f'./data/{dataset}/masks_{model}'

    references = index_nifti_by_lesion(gt_dir)
    predictions = index_nifti_by_lesion(pred_dir)
    missing = sorted(references.keys() - predictions.keys())
    extra = sorted(predictions.keys() - references.keys())
    if missing or extra:
        raise ValueError(
            f'[{dataset}] Lesion IDs differ. Missing predictions ({len(missing)}): {missing[:5]}. '
            f'Unexpected predictions ({len(extra)}): {extra[:5]}.'
        )

    for lesion_id in tqdm(sorted(references), desc=f"Evaluating {dataset}"):
        gt_path, pred_path = references[lesion_id], predictions[lesion_id]
        gt_image = sitk.ReadImage(str(gt_path))
        pred_image = sitk.ReadImage(str(pred_path))
        if any(image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1
               for image in (gt_image, pred_image)):
            raise ValueError(f'[{dataset}] Expected scalar 3D masks for {lesion_id}.')
        if (
            gt_image.GetSize() != pred_image.GetSize()
            or not np.allclose(gt_image.GetSpacing(), pred_image.GetSpacing(), rtol=0, atol=1e-4)
            or not np.allclose(gt_image.GetOrigin(), pred_image.GetOrigin(), rtol=0, atol=1e-4)
            or not np.allclose(gt_image.GetDirection(), pred_image.GetDirection(), rtol=0, atol=1e-5)
        ):
            raise ValueError(f'[{dataset}] Image grid mismatch for {lesion_id}.')
        gt = sitk.GetArrayFromImage(gt_image) > 0
        pred = sitk.GetArrayFromImage(pred_image) > 0

        dice, jaccard = compute_dice_jaccard(pred, gt)

        fname = os.path.basename(gt_path)
        ori_name = file_dict.get(fname, fname) if file_dict else fname
        test_tag = dataset.split('_')[-1].replace('Breast', '')
        model_tag = model

        results.append({
            "Dataset": test_tag,
            "Model": model_tag,
            "Filename": ori_name,
            "DSC": round(dice, 4),
            "JSC": round(jaccard, 4)
        })

if __name__ == "__main__":
    # model = 'nnunetv2'
    model = 'SAM2.1-L'

    datasets = ['Dataset010_TEST1', 'Dataset010_TEST2']
    results = []

    for dataset in datasets:
        json_path = f"./{dataset}.json"
        file_dict = None
        if os.path.exists(json_path):
            import json
            with open(json_path, 'r', encoding='utf-8') as f:
                file_dict = json.load(f)

        evaluate_model(dataset, model, results, file_dict)

    # Save to Excel
    df = pd.DataFrame(results)[["Dataset", "Model", "Filename", "DSC", "JSC"]]
    df.to_excel(f"results_{model}.xlsx", index=False)
    print(f"\n✅ Saved to results_{model}.xlsx")
