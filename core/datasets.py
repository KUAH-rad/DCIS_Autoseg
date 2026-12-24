import cv2
import random
import torch
import numpy as np
import os

import torch.nn.functional as F

import cv2
import torch
import numpy as np

from PIL import Image

# from core.HiSAM import *
# from core.HiSAM.utils import *

from torchvision.transforms.functional import adjust_brightness, adjust_contrast, adjust_saturation, adjust_hue

class CustomCompose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, mask):
        for transform in self.transforms:
            image, mask = transform(image, mask)
        return image, mask


class ColorJitter:
    def __init__(self, brightness=0.7, contrast=0.7, saturation=0.7, hue=0.5):
        self.brightness = [1-brightness, 1+brightness]
        self.contrast = [1-contrast, 1+contrast]
        self.saturation = [1-saturation, 1+saturation]
        self.hue = [-hue, hue]

    def __call__(self, image, label):
        image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        params = torch.randperm(4)
        factors = {
            0: torch.empty(1).uniform_(*self.brightness).item(),
            1: torch.empty(1).uniform_(*self.contrast).item(),
            2: torch.empty(1).uniform_(*self.saturation).item(),
            3: torch.empty(1).uniform_(*self.hue).item()
        }

        for idx in params:
            if idx == 0:
                image = adjust_brightness(image, factors[0])
            elif idx == 1:
                image = adjust_contrast(image, factors[1])
            elif idx == 2:
                image = adjust_saturation(image, factors[2])
            elif idx == 3:
                image = adjust_hue(image, factors[3])

        image = image.squeeze(0).permute(1, 2, 0).numpy().astype(np.uint8)
        return image, label



class RandomRotate:
    def __init__(self, angle=180.):
        self.angle = [-angle, angle]

    def apply(self, img, rm_img, bound_w, bound_h, interp=None, border_value=None):
        interp = interp if interp is not None else cv2.INTER_LINEAR
        return cv2.warpAffine(img, rm_img, (bound_w, bound_h), flags=interp, borderValue=border_value)
    
    def create_rotationmatrix(self, center, angle, bound_w, bound_h, offset=0):
        center_offset = (center[0] + offset, center[1] + offset)
        rm = cv2.getRotationMatrix2D(tuple(center_offset), angle, 1)
        rot_im_center = cv2.transform(center[None, None, :] + offset, rm)[0, 0, :]
        new_center = np.array([bound_w / 2, bound_h / 2]) + offset - rot_im_center
        rm[:, 2] += new_center
        return rm

    def __call__(self, image, label):
        image, label = image, label

        h, w = image.shape[:2]
        angle = np.random.uniform(*self.angle)
        center = np.array((w / 2, h / 2))
        abs_cos, abs_sin = (abs(np.cos(np.deg2rad(angle))), abs(np.sin(np.deg2rad(angle))))
        bound_w, bound_h = np.rint(
            [h * abs_sin + w * abs_cos, h * abs_cos + w * abs_sin]
        ).astype(int)
        rm_image = self.create_rotationmatrix(center, angle, bound_w, bound_h, offset=-0.5)

        image = self.apply(image, rm_image, bound_w, bound_h, cv2.INTER_NEAREST, (128,128,128))
        label = self.apply(label, rm_image, bound_w, bound_h, cv2.INTER_NEAREST, 0)
        assert image.shape[:2] == label.shape[:2]

        return image, label


class LargeScaleJitter:

    def __init__(self, output_size=1024, aug_scale_min=0.5, aug_scale_max=2.0):
        self.desired_size = output_size
        self.aug_scale_min = aug_scale_min
        self.aug_scale_max = aug_scale_max

    def __call__(self, image, label):
        image, label, image_size = image, label, torch.tensor(image.shape[:2])
        image_size = image_size.numpy()

        random_scale = np.random.rand(1) * (self.aug_scale_max - self.aug_scale_min) + self.aug_scale_min
        scaled_size = (random_scale * self.desired_size).round()
        scale = np.minimum(scaled_size / image_size[0], scaled_size / image_size[1])
        scaled_size = (image_size * scale).round().astype(np.int64)  # h, w

        scaled_image = cv2.resize(image, dsize=scaled_size[::-1], interpolation=cv2.INTER_LINEAR)
        scaled_label = cv2.resize(label, dsize=scaled_size[::-1], interpolation=cv2.INTER_LINEAR)

        # random crop
        crop_size = (min(self.desired_size, scaled_size[0]), min(self.desired_size, scaled_size[1]))
        margin_h = max(scaled_size[0] - crop_size[0], 0)
        margin_w = max(scaled_size[1] - crop_size[1], 0)
        offset_h = np.random.randint(0, margin_h + 1)
        offset_w = np.random.randint(0, margin_w + 1)
        crop_y1, crop_y2 = offset_h, offset_h + crop_size[0]
        crop_x1, crop_x2 = offset_w, offset_w + crop_size[1]

        scaled_image = scaled_image[crop_y1:crop_y2, crop_x1:crop_x2, :]
        scaled_label = scaled_label[crop_y1:crop_y2, crop_x1:crop_x2]

        # pad
        padding_h = max(self.desired_size - scaled_image.shape[0], 0)
        padding_w = max(self.desired_size - scaled_image.shape[1], 0)
        image = cv2.copyMakeBorder(scaled_image,0,padding_h,0,padding_w,cv2.BORDER_CONSTANT,value=(128,128,128))
        label = cv2.copyMakeBorder(scaled_label,0,padding_h,0,padding_w,cv2.BORDER_CONSTANT,value=0)

        return image, label


class ToTensor:
    def __init__(self):
        self.pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
        self.pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)

    def __call__(self, image, label):
        image = torch.from_numpy(image).permute(2, 0, 1)
        label = torch.from_numpy(label).unsqueeze(0)

        return (image - self.pixel_mean) / self.pixel_std, label

def data_augmentation(image, mode):
    if mode == 0:
        # original
        out = image.numpy()
    elif mode == 1:
        # flip up and down
        out = np.flipud(image)
    elif mode == 2:
        # rotate counterwise 90 degree
        out = np.rot90(image)
    elif mode == 3:
        # rotate 90 degree and flip up and down
        out = np.rot90(image)
        out = np.flipud(out)
    elif mode == 4:
        # rotate 180 degree
        out = np.rot90(image, k=2)
    elif mode == 5:
        # rotate 180 degree and flip
        out = np.rot90(image, k=2)
        out = np.flipud(out)
    elif mode == 6:
        # rotate 270 degree
        out = np.rot90(image, k=3)
    elif mode == 7:
        # rotate 270 degree and flip
        out = np.rot90(image, k=3)
        out = np.flipud(out)
    else:
        raise Exception('Invalid choice of image transformation')
    return out

def augment(img: np.ndarray):

    hflip = random.random() < 0.5
    vflip = random.random() < 0.5
    rot90 = random.random() < 0.5

    if hflip:
        img = cv2.flip(img, 1)
    if vflip:
        img = cv2.flip(img, 0)
    if rot90:
        img = img.transpose(1, 0, 2)
    return img

def augment_ir(*args):
    out = []
    flag_aug = random.randint(1, 7)
    for data in args:
        out.append(data_augmentation(data, flag_aug).copy())
    return out

def crop_image(hr_image: np.ndarray, lr_patch_size: int, scale: int):

    h, w, _ = hr_image.shape

    gt_patch_size = lr_patch_size * scale

    top = random.randint(0, h - gt_patch_size)
    left = random.randint(0, w - gt_patch_size)

    hr_image = hr_image[top:top + gt_patch_size, left:left + gt_patch_size, ...]
    
    return hr_image

def crop_img(image, base=64):
    h = image.shape[0]
    w = image.shape[1]
    crop_h = h % base
    crop_w = w % base
    return image[crop_h // 2:h - crop_h + crop_h // 2, crop_w // 2:w - crop_w + crop_w // 2, :]

def crop_image_pair(hr_image: np.ndarray, lr_image: np.ndarray, lr_patch_size: int, scale: int):

    h, w, _ = hr_image.shape

    gt_patch_size = lr_patch_size * scale

    top = random.randint(0, h - gt_patch_size)
    left = random.randint(0, w - gt_patch_size)

    hr_image = hr_image[top:top + gt_patch_size, left:left + gt_patch_size, ...]
    lr_image = lr_image[top:top + gt_patch_size, left:left + gt_patch_size, ...]
    
    return hr_image, lr_image

def find_files(directory, pattern):
    paths = []
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_file() and entry.name.endswith(pattern):
                paths.append(entry.path)
            elif entry.is_dir():
                find_files(entry.path, pattern)
    return paths

def find_file_from_hr(hr_paths):
    lr_paths = []
    for hr_path in hr_paths:
        dir_name = os.path.dirname(os.path.dirname(hr_path)) + "/HR"
        name = hr_path.split('/')[-1].split('_')[0]
        suffix = os.path.splitext(hr_path)[1]
        nonhazy_name = dir_name + "/" + name + suffix
        lr_paths.append(nonhazy_name)
    return lr_paths


def denormalize(image: torch.Tensor):
    image = image * 255
    image = image.cpu().detach().numpy()
    return image.astype(np.uint8)

class TextDataset(torch.utils.data.Dataset):
    def __init__(self, directory="./data", domain="Train", data=''):
        postfixes = (".jpg", ".JPG", ".png", ".PNG")
        if data == '':
            self.image_paths = sorted(find_files(os.path.join(directory, f"TotalText/{domain}/image"), postfixes))
            self.mask_paths = sorted(find_files(os.path.join(directory, f"TotalText/{domain}/mask"), postfixes))
            self.image_paths += sorted(find_files(os.path.join(directory, f"HierText/{domain}/image"), postfixes))
            self.mask_paths += sorted(find_files(os.path.join(directory, f"HierText/{domain}/mask"), postfixes))
        else:
            self.image_paths = sorted(find_files(os.path.join(directory, f"{data}/{domain}/image"), postfixes))
            self.mask_paths = sorted(find_files(os.path.join(directory, f"{data}/{domain}/mask"), postfixes))

        if domain == "Test" and data == '':
            self.image_paths = sorted(find_files(os.path.join(directory, f"TotalText/Test/image"), postfixes))
            self.mask_paths = sorted(find_files(os.path.join(directory, f"TotalText/Test/mask"), postfixes))
            self.image_paths += sorted(find_files(os.path.join(directory, f"HierText/Val/image"), postfixes))[:300]
            self.mask_paths += sorted(find_files(os.path.join(directory, f"HierText/Val/mask"), postfixes))[:300]
        elif domain == "Test" and data == "HierText":
            self.image_paths += sorted(find_files(os.path.join(directory, f"HierText/Val/image"), postfixes))[:300]
            self.mask_paths += sorted(find_files(os.path.join(directory, f"HierText/Val/mask"), postfixes))[:300]
        elif domain == "Test" and data == "TotalText":
            self.image_paths = sorted(find_files(os.path.join(directory, f"TotalText/Test/image"), postfixes))
            self.mask_paths = sorted(find_files(os.path.join(directory, f"TotalText/Test/mask"), postfixes))



    def __len__(self):
        if len(self.image_paths) != len(self.mask_paths):
            raise ValueError("The number of images and masks do not match.")
        return len(self.image_paths)

    def __getitem__(self, i):
        image = cv2.cvtColor(cv2.imread(self.image_paths[i]), cv2.COLOR_BGR2RGB)
        mask = np.asarray(Image.open(self.mask_paths[i]))

        if self.transform is not None:
            image, mask = self.transform(
                image,
                mask.astype(np.float32)
            )
        
        return image, mask
