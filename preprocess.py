import os
import glob
import SimpleITK as sitk
import numpy as np
import cv2
import tqdm
from PIL import Image

# Configuration
# dataset = 'Dataset009_BreastA1B123'
# domain = 'train'

# dataset = 'Dataset010_TEST1'
# domain = 'test1'

dataset = ' '
domain = ' '

tag = dataset.split('_')[0]  # Extract tag from dataset name

base_path = f'./data/{dataset}'
output_image_dir = f'./data/{domain}/image/'
output_mask_dir = f'./data/{domain}/mask/'

os.makedirs(output_image_dir, exist_ok=True)
os.makedirs(output_mask_dir, exist_ok=True)

# Load image and label paths
image_paths = sorted(glob.glob(os.path.join(base_path, 'images', tag + '_*.nii.gz')))
label_paths = sorted(glob.glob(os.path.join(base_path, 'labels', tag + '_*.nii.gz')))

# Process each pair
for image_path, label_path in tqdm.tqdm(list(zip(image_paths, label_paths))):
    # Read image and label volumes
    image = sitk.ReadImage(image_path)
    label = sitk.ReadImage(label_path)

    image_array = sitk.GetArrayFromImage(image)  # [z, y, x]
    label_array = sitk.GetArrayFromImage(label)

    # Normalize image to 0~255 range (volume-wise)
    img_min, img_max = np.min(image_array), np.max(image_array)
    image_norm = ((image_array - img_min) / (img_max - img_min + 1e-8) * 255).astype(np.uint8)

    # Binarize label
    label_bin = (label_array > 0).astype(np.uint8)

    # Extract base file name
    file_prefix = os.path.basename(image_path).replace('_0000.nii.gz', '')

    # Save slices
    for i in range(image_norm.shape[0]):
        img_filename = f"{file_prefix}_slice_{i:03d}.png"
        mask_filename = f"{file_prefix}_slice_{i:03d}.png"

        # Save image slice
        cv2.imwrite(os.path.join(output_image_dir, img_filename), image_norm[i])

        # Save mask slice as paletted PNG
        mask_img = Image.fromarray(label_bin[i].astype(np.uint8), mode='P')
        mask_img.putpalette(np.asarray([[0, 0, 0], [255, 255, 255]]))  # 0: black, 1: white
        mask_img.save(os.path.join(output_mask_dir, mask_filename))
