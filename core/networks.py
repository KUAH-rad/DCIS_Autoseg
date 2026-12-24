import torch
import numpy as np
import sanghyunjo as shjo
from collections import OrderedDict

from torch.nn import functional as F
from fvcore.nn import FlopCountAnalysis

from core.utils import tensor2img
import cv2

from .OmniSR import OmniSR
from .PLKSR import PLKSR
from .DRCT import DRCT, DRCT_L
from .SeemoRe import SeemoRe_T, SeemoRe_L, SeemoRe_XL, SeemoRe_XXL
# from .MambaIR import MambaIR
# from .MambaIRv2 import MambaIRv2_S, MambaIRv2_B, MambaIRv2_L
from .CRAFT import CRAFT
from .HAT import HAT
from .MoCE_IR import MoCE_IR
from .HiSAM import HiSAM1
from .HiSAM import HiSAM2

# if shjo.linux(): # due to models relying on on OS-specific libraries
#     from .MAT import MAT

class UnifiedSRModel:
    def __init__(self, arch="SeemoRe_T", device=torch.device('cuda:0')):
        super().__init__()

        self.device = device
        self.model: SeemoRe_T = eval(arch)()

        self.model.eval()
        self.model.to(self.device)

    def load(self, pt_path="./weights/SeemoRe_T.pt"):
        weights = torch.load(pt_path, map_location='cpu')
        if "MoCE_IR" in pt_path:
            # new_weights = OrderedDict()
            # for key, value in weights.items():
            #     if key.startswith("net."):
            #         new_key = key[len("net."):]
            #         new_weights[new_key] = value
            # weights = new_weights
            if 'state_dict' in weights:
                weights = weights['state_dict']
                new_weights = OrderedDict()
                for key, value in weights.items():
                    if key.startswith("net."):
                        new_key = key[len("net."):]
                        new_weights[new_key] = value
                weights = new_weights

        
        if "DarkIR" in pt_path:
            if 'state_dict' in weights:
                weights = weights['state_dict']
                new_weights = OrderedDict()
                for key, value in weights.items():
                    if key.startswith("net."):
                        new_key = key[len("net."):]
                        new_weights[new_key] = value
                weights = new_weights

        self.model.load_state_dict(weights, strict=True)

    def postprocess(self, images: torch.Tensor) -> np.ndarray:
        image = images[0].cpu().detach().float().clamp_(0., 1.)
        image = image.numpy().transpose(1, 2, 0)
        image = shjo.convert(image, 'rgb2bgr')
        image = (image * 255.0).round()
        return image.astype(np.uint8)

    def preprocess(self, image: np.ndarray, rescale=1.0) -> torch.Tensor:
        image = image.astype(np.float32) / 255.0
        image = shjo.convert(image, 'bgr2rgb')
        image: torch.Tensor = torch.from_numpy(image.transpose(2, 0, 1))[None]
        
        if rescale != 1.0:
            resize_kwargs = {
                'scale_factor': rescale,
                'mode': 'bicubic',
                'antialias': True,
            }
            image = F.interpolate(image, **resize_kwargs)
        
        return image.to(self.device)
    
    def preprocess_ir(self, images: np.ndarray) -> np.ndarray:
        image = images.astype(np.float32) / 255.0
        image = shjo.convert(image, 'bgr2rgb')
        image: torch.Tensor = torch.from_numpy(image.transpose(2, 0, 1))[None]

        # multiple = 8
        # _, _, self.H, self.W = image.shape
        # pad_h = (multiple - self.H % multiple) % multiple
        # pad_w = (multiple - self.W % multiple) % multiple
        # image = F.pad(image, (0, pad_w, 0, pad_h), value = 0)
        return image.to(self.device)


        # image = images.astype(np.float32) / 255.0
        # image = shjo.convert(image, 'bgr2rgb')
        # image: torch.Tensor = torch.from_numpy(image.transpose(2, 0, 1))[None]
        # min_max = (-1, 1)
        # image = image * (min_max[1] - min_max[0]) + min_max[0]

        # return image.to(self.device)
        
    def postprocess_ir(self, images: torch.Tensor) -> np.ndarray:
        image = torch.clamp(images, 0., 1.)
        # image = image[:,:, :self.H, :self.W]
        image = image[0].cpu().detach().float()
        image = image.numpy().transpose(1, 2, 0)
        image = shjo.convert(image, 'rgb2bgr')
        image = (image * 255.0).round()
        return image.astype(np.uint8)

        # image = tensor2img(images, min_max=(-1, 1))
        # if image.shape[0] != image.shape[1]: # lolv1 and lolv2-real
        #     image = image[8:408, 4:604,:]

        
        # return image

    
    @torch.no_grad()
    def get_params(self, input_size=(1, 3, 64, 64)):
        params = shjo.count_params(self.model.parameters())
        flops = FlopCountAnalysis(self.model, torch.randn(*input_size).to(self.device))
        return params, flops.total()

    @torch.no_grad()
    def predict(self, image: np.ndarray, rescale=1.0) -> np.ndarray:
        lr_images = self.preprocess(image, rescale)
        hr_images = self.model(lr_images)
        return self.postprocess(hr_images)
    
    @torch.no_grad()
    def predict_IR(self, image: np.ndarray) -> np.ndarray:
        lr_images = self.preprocess_ir(image)
        hr_images = self.model(lr_images)
        # print(torch.mean(hr_images)); input()
        return self.postprocess_ir(hr_images)

    @torch.no_grad()
    def predict_mamba(self, image: np.ndarray, rescale=1.0) -> np.ndarray:
        lr_images = self.preprocess(image, rescale)
        _, C, h, w = lr_images.size()
        split_token_h = h // 200 + 1  # number of horizontal cut sections
        split_token_w = w // 200 + 1  # number of vertical cut sections
        # padding
        mod_pad_h, mod_pad_w = 0, 0
        if h % split_token_h != 0:
            mod_pad_h = split_token_h - h % split_token_h
        if w % split_token_w != 0:
            mod_pad_w = split_token_w - w % split_token_w
        img = F.pad(lr_images, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        _, _, H, W = img.size()
        split_h = H // split_token_h  # height of each partition
        split_w = W // split_token_w  # width of each partition
        # overlapping
        shave_h = split_h // 10
        shave_w = split_w // 10
        scale = 4
        ral = H // split_h
        row = W // split_w
        slices = []  # list of partition borders
        for i in range(ral):
            for j in range(row):
                if i == 0 and i == ral - 1:
                    top = slice(i * split_h, (i + 1) * split_h)
                elif i == 0:
                    top = slice(i*split_h, (i+1)*split_h+shave_h)
                elif i == ral - 1:
                    top = slice(i*split_h-shave_h, (i+1)*split_h)
                else:
                    top = slice(i*split_h-shave_h, (i+1)*split_h+shave_h)
                if j == 0 and j == row - 1:
                    left = slice(j*split_w, (j+1)*split_w)
                elif j == 0:
                    left = slice(j*split_w, (j+1)*split_w+shave_w)
                elif j == row - 1:
                    left = slice(j*split_w-shave_w, (j+1)*split_w)
                else:
                    left = slice(j*split_w-shave_w, (j+1)*split_w+shave_w)
                temp = (top, left)
                slices.append(temp)
        img_chops = []  # list of partitions
        for temp in slices:
            top, left = temp
            img_chops.append(img[..., top, left])

        outputs = []
        for chop in img_chops:
            out = self.model(chop)  # image processing of each partition
            outputs.append(out)

        _img = torch.zeros(1, C, H * scale, W * scale)
        for i in range(ral):
            for j in range(row):
                top = slice(i * split_h * scale, (i + 1) * split_h * scale)
                left = slice(j * split_w * scale, (j + 1) * split_w * scale)
                if i == 0:
                    _top = slice(0, split_h * scale)
                else:
                    _top = slice(shave_h * scale, (shave_h + split_h) * scale)
                if j == 0:
                    _left = slice(0, split_w * scale)
                else:
                    _left = slice(shave_w * scale, (shave_w + split_w) * scale)
                _img[..., top, left] = outputs[i * row + j][..., _top, _left]
        self.output = _img
        _, _, h, w = self.output.size()
        self.output = self.output[:, :, 0:h - mod_pad_h * scale, 0:w - mod_pad_w * scale]
        return self.postprocess(self.output)