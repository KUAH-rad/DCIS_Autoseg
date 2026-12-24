import cv2
import numpy as np
import sanghyunjo as shjo

from typing import Tuple

class PSNR_SSIM:
    def __init__(self):
        # for SSIM
        self.c1 = (0.01 * 255)**2
        self.c2 = (0.03 * 255)**2
        self.kernel = cv2.getGaussianKernel(11, 1.5)
        self.kernel = np.outer(self.kernel, self.kernel.transpose())

        self.clear()

    def clear(self, tags: list=['PSNR', 'SSIM']):
        self.meter_dict = {tag: [] for tag in tags}
    
    def preprocess(self, bgr_image: np.ndarray, margin: int=4) -> np.ndarray:
        bgr_image = bgr_image[margin:-margin, margin:-margin, ...]
        bgr_image = bgr_image.astype(np.float64)

        return np.dot(bgr_image, [
            24.966 / 255.,  # B
            128.553 / 255., # G
            65.481 / 255.   # R
        ]) + 16.0
    
    def ssim(self, pred: np.ndarray, gt: np.ndarray) -> float:
        mu1 = cv2.filter2D(pred, -1, self.kernel)[5:-5, 5:-5]
        mu2 = cv2.filter2D(gt, -1, self.kernel)[5:-5, 5:-5]

        mu1_sq = mu1**2
        mu2_sq = mu2**2
        mu1_mu2 = mu1*mu2

        sigma1_sq: np.ndarray = cv2.filter2D(pred**2, -1, self.kernel)[5:-5, 5:-5] - mu1_sq
        sigma2_sq: np.ndarray = cv2.filter2D(gt**2, -1, self.kernel)[5:-5, 5:-5] - mu2_sq
        sigma12: np.ndarray = cv2.filter2D(pred*gt, -1, self.kernel)[5:-5, 5:-5] - mu1_mu2

        ssim_map = ((2*mu1_mu2 + self.c1) * (2*sigma12 + self.c2)) / ((mu1_sq + mu2_sq + self.c1) * (sigma1_sq + sigma2_sq + self.c2))
        return float(ssim_map.mean())
    
    def psnr(self, pred: np.ndarray, gt: np.ndarray) -> float:
        mse = np.mean((pred - gt) ** 2)
        if mse == 0:
            return float('inf')
        return 10 * np.log10((255 ** 2) / mse)
    
    def match(self, pred: np.ndarray, gt: np.ndarray):
        # interpolate the predicted image to match the ground truth size
        th, tw = gt.shape[:2]
        ph, pw = pred.shape[:2]
        
        if th != ph or tw != pw:
            pred = shjo.resize(pred, (tw, th))

        return pred
    
    def add(self, pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
        pred = self.match(pred, gt)
        pred, gt = list(map(self.preprocess, [pred, gt]))

        psnr = self.psnr(pred, gt)
        ssim = self.ssim(pred, gt)

        self.meter_dict['PSNR'].append(psnr)
        self.meter_dict['SSIM'].append(ssim)

        return round(psnr, 2), round(ssim, 4)
    
    def get(self) -> dict:
        result_dict = {}

        for tag in self.meter_dict.keys():
            if tag == 'PSNR': ndigits = 2
            else: ndigits = 4

            result_dict[tag] = round(np.mean(self.meter_dict[tag]), ndigits)
        
        self.clear() # clear the meter_dict after getting the result
        return result_dict
    
