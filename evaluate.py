import os
import SimpleITK as sitk
import numpy as np
import pandas as pd
from glob import glob
from tqdm import tqdm

def load_nifti_image(path):
    image = sitk.ReadImage(path)
    array = sitk.GetArrayFromImage(image)
    return (array > 0).astype(np.uint8)

def compute_dice_jaccard(pred, gt, smooth=1e-5):
    intersection = np.sum(pred * gt)
    union = np.sum(pred) + np.sum(gt)

    dice = (2. * intersection + smooth) / (union + smooth)

    jaccard_union = np.sum(np.logical_or(pred, gt))
    jaccard = (intersection + smooth) / (jaccard_union + smooth)

    return dice, jaccard

def evaluate_model(dataset, model, results, file_dict=None):
    gt_dir = f'./data/{dataset}/Tr_labels'
    pred_dir = f'./data/{dataset}/masks_{model}'

    gt_paths = sorted(glob(os.path.join(gt_dir, '*.nii.gz')))
    pred_paths = sorted(glob(os.path.join(pred_dir, '*.nii.gz')))

    assert len(gt_paths) == len(pred_paths), f"[{dataset}] File count mismatch."

    for gt_path, pred_path in tqdm(zip(gt_paths, pred_paths), total=len(gt_paths), desc=f"Evaluating {dataset}"):
        gt = load_nifti_image(gt_path)
        pred = load_nifti_image(pred_path)

        if gt.shape != pred.shape:
            raise ValueError(f"Shape mismatch: {os.path.basename(gt_path)}")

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
