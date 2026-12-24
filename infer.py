import os
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm
from core.HiSAM import HiSAM2
from core.utils import get_lora

import torch
import cv2

def preprocess_image(volume_np):
    vmin, vmax = np.min(volume_np), np.max(volume_np)
    norm = (volume_np - vmin) / (vmax - vmin + 1e-8)
    return (norm * 255).astype(np.uint8)

def run_inference_on_volume(model, volume_np):
    model.eval()
    volume_np = preprocess_image(volume_np)
    result_mask = []

    for slice_np in volume_np:
        input_img = cv2.cvtColor(slice_np, cv2.COLOR_GRAY2RGB)
        with torch.no_grad():
            pred = model.inference(input_img)[0].squeeze().cpu().numpy()
        result_mask.append((pred > 0).astype(np.uint8))

    return np.stack(result_mask, axis=0)

def infer_and_save(dataset='Dataset010_TEST2', model_tag='HiSAM'):
    input_dir = f'./data/{dataset}/imagesTr'
    output_dir = f'./data/{dataset}/masks_{model_tag}'
    os.makedirs(output_dir, exist_ok=True)

    image_paths = sorted([f for f in os.listdir(input_dir) if f.endswith('_0000.nii.gz')])

    os.environ["USE_ADAPTER"] = 'true'

    model = HiSAM2(model_name='HiSAM2.1_L')
    model.load_state_dict(torch.load('./experiments/SAM2.1/best.pth', map_location='cpu'))
    model.cuda()

    for filename in tqdm(image_paths, desc="Inferring"):
        input_path = os.path.join(input_dir, filename)
        image = sitk.ReadImage(input_path)
        volume_np = sitk.GetArrayFromImage(image)

        pred_mask = run_inference_on_volume(model, volume_np)

        pred_img = sitk.GetImageFromArray(pred_mask.astype(np.uint8))
        pred_img.CopyInformation(image)

        save_path = os.path.join(output_dir, filename.replace('_0000', ''))
        sitk.WriteImage(pred_img, save_path)

    print(f"\n✅ Saved predictions to: {output_dir}")

if __name__ == "__main__":
    # infer_and_save(dataset='Dataset010_TEST1', model_tag='HiSAM')
    infer_and_save(dataset='Dataset010_TEST2', model_tag='HiSAM')
