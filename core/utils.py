import cv2
import math

import warnings
import numpy as np
from typing import List
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

import torch
from torch import nn
import torch.nn.functional as F

import sanghyunjo as shjo

from PIL import Image

from tqdm import tqdm

colors = shjo.get_colors()
colors[1] = [32, 167, 132]

weight_mapping = {
    "HiSAM1_L": "sam_vit_l",
    "HiSAM1_H": "sam_vit_h",
    "HiSAM2_T": "sam2_hiera_t",
    "HiSAM2_L": "sam2_hiera_l",
    "HiSAM2.1_T": "sam2.1_hiera_t",
    "HiSAM2.1_L": "sam2.1_hiera_l"
}

def postprocess(images: torch.Tensor) -> np.ndarray:
        image = images[0].cpu().detach().float().clamp_(0., 1.)
        image = image.numpy().transpose(1, 2, 0)
        image = shjo.convert(image, 'rgb2bgr')
        image = (image * 255.0).round()
        return image.astype(np.uint8)

def preprocess(image: np.ndarray, rescale=1.0) -> torch.Tensor:
    # image = crop_img(image, base=16)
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
    
    return image.to('cuda')

def crop_img(image, base=64):
    h = image.shape[0]
    w = image.shape[1]
    crop_h = h % base
    crop_w = w % base
    return image[crop_h // 2:h - crop_h + crop_h // 2, crop_w // 2:w - crop_w + crop_w // 2, :]


def tensor2img(tensor, rgb2bgr=True, out_type=np.uint8, min_max=(0, 1)):
    tensor = tensor.squeeze(0).detach().cpu().clamp(*min_max)
    tensor = (tensor - min_max[0]) / (min_max[1] - min_max[0])  # Normalize
    img_np = tensor.numpy().transpose(1, 2, 0)  # (C, H, W) → (H, W, C)
    img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    img_np = (img_np * 255.0).round()
    return img_np.astype(out_type)

def bgr2ycbcr(img):
    out_img = np.dot(img, [24.966, 128.553, 65.481]) + 16.0
    out_img = out_img / 255.
    return out_img

def to_y_channel(img):
    img = img.astype(np.float32) / 255.
    if img.ndim == 3 and img.shape[2] == 3:
        img = bgr2ycbcr(img)
        img = img[..., None]
    return img * 255.

def _ssim_(img, img2):
    c1 = (0.01 * 255)**2
    c2 = (0.03 * 255)**2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img, -1, window)[5:-5, 5:-5]  # valid mode for window size 11
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean()

def calculate_ssim(img: np.ndarray, img2: np.ndarray, crop_border=4, test_y_channel=True):
    if crop_border != 0:
        img = img[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    if test_y_channel:
        img = to_y_channel(img)
        img2 = to_y_channel(img2)

    img = img.astype(np.float64)
    img2 = img2.astype(np.float64)

    ssims = []
    for i in range(img.shape[2]):
        ssims.append(_ssim_(img[..., i], img2[..., i]))
    return np.array(ssims).mean()

def calculate_psnr(img, img2, crop_border=4, test_y_channel=True):
    if crop_border != 0:
        img = img[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    if test_y_channel:
        img = to_y_channel(img)
        img2 = to_y_channel(img2)

    img = img.astype(np.float64)
    img2 = img2.astype(np.float64)

    mse = np.mean((img - img2)**2)
    if mse == 0:
        return float('inf')
    return 10. * np.log10(255. * 255. / mse)

def charbonnier_loss(pred, target, weight=None, reduction='mean', eps=1e-12):
    loss = torch.sqrt((pred - target) ** 2 + eps)

    if weight is not None:
        loss = loss * weight

    if reduction == 'mean':
        return loss.mean()

class L1Loss(nn.Module):
    def __init__(self, loss_weight=1.0):
        super(L1Loss, self).__init__()
        self.loss_weight = loss_weight

    def forward(self, pred, target):

        return self.loss_weight * F.l1_loss(pred, target, reduction='mean')
    
class L1LossEdge(nn.Module):

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(L1LossEdge, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}.')
        
        self.loss_weight = loss_weight
        self.reduction = reduction
        self.loss_edge = EdgeLoss()

    def forward(self, pred, target, weight=None, **kwargs):

        return F.l1_loss(pred, target, weight, reduction=self.reduction) + self.loss_weight * self.loss_edge(pred, target)
    
class L2Loss(nn.Module):
    def __init__(self, loss_weight=1.0):
        super(L2Loss, self).__init__()
        self.loss_weight = loss_weight
        self.l2_loss = torch.nn.MSELoss()

    def forward(self, pred, target):

        return self.loss_weight * self.l2_loss(pred, target)
    

class FFTLoss(nn.Module):
    def __init__(self, loss_weight=1.0):
        super(FFTLoss, self).__init__()
        self.loss_weight = loss_weight
        self.criterion = torch.nn.L1Loss(reduction='mean')

    def forward(self, pred, target):
        pred_fft = torch.fft.rfft2(pred)
        target_fft = torch.fft.rfft2(target)

        pred_fft = torch.stack([pred_fft.real, pred_fft.imag], dim=-1)
        target_fft = torch.stack([target_fft.real, target_fft.imag], dim=-1)

        return self.loss_weight * self.criterion(pred_fft, target_fft)

class CharbonnierLoss(nn.Module):

    def __init__(self, loss_weight=1.0, reduction='mean', eps=1e-12):
        super(CharbonnierLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}.')

        self.loss_weight = loss_weight
        self.reduction = reduction
        self.eps = eps

    def forward(self, pred, target, weight=None, **kwargs):

        return self.loss_weight * charbonnier_loss(pred, target, weight, eps=self.eps, reduction=self.reduction)

class EdgeLoss(nn.Module):
    def __init__(self):
        super(EdgeLoss, self).__init__()
        k = torch.Tensor([[.05, .25, .4, .25, .05]])
        self.kernel = torch.matmul(k.t(),k).unsqueeze(0).repeat(3,1,1,1)
        if torch.cuda.is_available():
            self.kernel = self.kernel.cuda()
        self.loss = CharbonnierLoss()

    def conv_gauss(self, img):
        n_channels, _, kw, kh = self.kernel.shape
        img = F.pad(img, (kw//2, kh//2, kw//2, kh//2), mode='replicate')
        return F.conv2d(img, self.kernel, groups=n_channels)

    def laplacian_kernel(self, current):
        filtered    = self.conv_gauss(current)    
        down        = filtered[:,:,::2,::2]               
        new_filter  = torch.zeros_like(filtered)
        new_filter[:,:,::2,::2] = down*4                  
        filtered    = self.conv_gauss(new_filter) 
        diff = current - filtered
        return diff

    def forward(self, x, y):
        loss = self.loss(self.laplacian_kernel(x), self.laplacian_kernel(y))

        return loss
    

class LinearWarmupCosineAnnealingLR(_LRScheduler):
    """Sets the learning rate of each parameter group to follow a linear warmup schedule between warmup_start_lr
    and base_lr followed by a cosine annealing schedule between base_lr and eta_min.
    .. warning::
        It is recommended to call :func:`.step()` for :class:`LinearWarmupCosineAnnealingLR`
        after each iteration as calling it after each epoch will keep the starting lr at
        warmup_start_lr for the first epoch which is 0 in most cases.
    .. warning::
        passing epoch to :func:`.step()` is being deprecated and comes with an EPOCH_DEPRECATION_WARNING.
        It calls the :func:`_get_closed_form_lr()` method for this scheduler instead of
        :func:`get_lr()`. Though this does not change the behavior of the scheduler, when passing
        epoch param to :func:`.step()`, the user should call the :func:`.step()` function before calling
        train and validation methods.
    Example:
        >>> layer = nn.Linear(10, 1)
        >>> optimizer = Adam(layer.parameters(), lr=0.02)
        >>> scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=10, max_epochs=40)
        >>> #
        >>> # the default case
        >>> for epoch in range(40):
        ...     # train(...)
        ...     # validate(...)
        ...     scheduler.step()
        >>> #
        >>> # passing epoch param case
        >>> for epoch in range(40):
        ...     scheduler.step(epoch)
        ...     # train(...)
        ...     # validate(...)
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_epochs: int,
        max_epochs: int,
        warmup_start_lr: float = 0.0,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        """
        Args:
            optimizer (Optimizer): Wrapped optimizer.
            warmup_epochs (int): Maximum number of iterations for linear warmup
            max_epochs (int): Maximum number of iterations
            warmup_start_lr (float): Learning rate to start the linear warmup. Default: 0.
            eta_min (float): Minimum learning rate. Default: 0.
            last_epoch (int): The index of last epoch. Default: -1.
        """
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.warmup_start_lr = warmup_start_lr
        self.eta_min = eta_min

        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        """Compute learning rate using chainable form of the scheduler."""
        if not self._get_lr_called_within_step:
            warnings.warn(
                "To get the last learning rate computed by the scheduler, " "please use `get_last_lr()`.",
                UserWarning,
            )

        if self.last_epoch == 0:
            return [self.warmup_start_lr] * len(self.base_lrs)
        if self.last_epoch < self.warmup_epochs:
            return [
                group["lr"] + (base_lr - self.warmup_start_lr) / (self.warmup_epochs - 1)
                for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups)
            ]
        if self.last_epoch == self.warmup_epochs:
            return self.base_lrs
        if (self.last_epoch - 1 - self.max_epochs) % (2 * (self.max_epochs - self.warmup_epochs)) == 0:
            return [
                group["lr"]
                + (base_lr - self.eta_min) * (1 - math.cos(math.pi / (self.max_epochs - self.warmup_epochs))) / 2
                for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups)
            ]

        return [
            (1 + math.cos(math.pi * (self.last_epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)))
            / (
                1
                + math.cos(
                    math.pi * (self.last_epoch - self.warmup_epochs - 1) / (self.max_epochs - self.warmup_epochs)
                )
            )
            * (group["lr"] - self.eta_min)
            + self.eta_min
            for group in self.optimizer.param_groups
        ]

    def _get_closed_form_lr(self) -> List[float]:
        """Called when epoch is passed as a param to the `step` function of the scheduler."""
        if self.last_epoch < self.warmup_epochs:
            return [
                self.warmup_start_lr + self.last_epoch * (base_lr - self.warmup_start_lr) / (self.warmup_epochs - 1)
                for base_lr in self.base_lrs
            ]

        return [
            self.eta_min
            + 0.5
            * (base_lr - self.eta_min)
            * (1 + math.cos(math.pi * (self.last_epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)))
            for base_lr in self.base_lrs
        ]
    
def get_preprocess_shape(oldh, oldw, long_side_length):
    scale = long_side_length * 1.0 / max(oldh, oldw)
    newh, neww = oldh * scale, oldw * scale
    neww = int(neww + 0.5)
    newh = int(newh + 0.5)
    return (newh, neww)

def mean_square_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor
):
    loss = F.mse_loss(inputs, targets)
    return loss

def loss_iou_mse(pred_iou, src_masks, target_masks):

    with torch.no_grad():
        src_masks = src_masks > 0
        src_masks = src_masks.type(torch.int).flatten(1)  # (bs,1024*1024)
        target_masks = (target_masks > 0.5).type(torch.int).flatten(1)
        area_src = src_masks.sum(dim=1)
        area_target = target_masks.sum(dim=1)
        intersection = (src_masks * target_masks).sum(dim=1)
        gt_iou = intersection / (area_src + area_target - intersection + 1e-6)
        gt_iou = gt_iou.reshape(-1, 1)
    loss_mse = mean_square_loss(pred_iou, gt_iou)
    del src_masks
    del target_masks
    return loss_mse

def dice_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):

    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks

def sigmoid_focal_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
        alpha: float = 0.25,
        gamma: float = 2,
        mask_threshold: float = 0.0
    ):

    prob = inputs.sigmoid()

    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    return loss.mean(1).sum() / num_masks

def loss_masks(src_masks, target_masks, num_masks):
    src_masks = src_masks.flatten(1)
    target_masks = target_masks.flatten(1)
    loss_focal = sigmoid_focal_loss(src_masks, target_masks, num_masks)
    loss_dice = dice_loss(src_masks, target_masks, num_masks)
    del src_masks
    del target_masks
    return loss_focal, loss_dice

def checkpoint_filtering(checkpoint: dict): # ex) {"model": model.state_dict()}
    new_pt_file = {}

    model_state_dict = checkpoint["model"]
    
    new_model_state_dict = {
        key: value for key, value in model_state_dict.items()
        if ("image_encoder" not in key and "prompt_encoder" not in key) or 
        ("image_encoder" in key and "Adapter" in key)
    }
    
    new_pt_file["model"] = new_model_state_dict

    return new_pt_file

def get_IandU(pred, gt, m=None):
    if pred.dtype not in [bool, np.uint8, np.int32, np.int64, int]:
        raise ValueError
    if gt.dtype not in [bool, np.uint8, np.int32, np.int64, int]:
        raise ValueError
    pred = pred.copy().astype(int)
    gt = (gt.copy() > 0).astype(int)
    max_index = 2

    if m is None:
        m = np.ones(pred.shape, dtype=np.uint8)
    mgt = m * (gt >= 0) & (gt < max_index)
    gt[mgt == 0] = max_index
    # here set it with a new "ignore" index

    mx = mgt * ((pred >= 0) & (pred < max_index))
    pred[mx == 0] = max_index

    bdd_index = max_index + 1 

    cmp = np.bincount(
        (pred + gt * bdd_index).flatten()
    )  # bincount = [0, 1, 2, 3, 4] (각각의 값이 몇 번 나왔는지)
    cm = np.zeros((bdd_index * bdd_index)).astype(int)
    cm[0 : len(cmp)] = cmp
    cm = cm.reshape(bdd_index, bdd_index)

    pdn = cm.sum(axis=0)
    gtn = cm.sum(axis=1)
    tp = np.diag(cm)
    intersection = tp[:max_index].tolist()  # remove ignore
    union = pdn + gtn - tp
    union = union[:max_index].tolist()
    return {"intersection": intersection, "union": union}


def label_count(x, m=None):
    if x.dtype not in [bool, np.uint8, np.int32, np.int64, int]:
        raise ValueError
    x = x.copy().astype(int)
    max_index = 2

    if m is None:
        m = np.ones(x.shape, dtype=int)
    else:
        m = (m > 0).astype(int)

    mx = m * (x >= 0) & (x < max_index)
    # here set it with a new "ignore" index
    x[mx == 0] = max_index

    counti = np.bincount(x.flatten())
    counti = counti[0:max_index]
    counti = list(counti)
    if len(counti) < max_index:
        counti += [0] * (max_index - len(counti))
    return counti

def evaluate_model(model, test_loader):
    evaluator = Evaluator()
    # count = 0

    for image, mask in tqdm(test_loader, desc=f"Validation"):
        # count += 1

        # print(mask.shape, mask.dtype, mask.min(), mask.max())

        with torch.no_grad():
            # print(image.shape, image.dtype, image.min(), image.max()); input()
            hr_masks = model.inference(image.squeeze(0).numpy())

        # if count < 5:
        #     save_image = hr_masks[0].squeeze(0).detach().cpu().numpy() > 0.0
        #     save_image = save_image.astype(np.uint8)
        #     save_image = Image.fromarray(save_image.astype(np.uint8)).convert('P')
        #     save_image.putpalette(colors)

        save_mask = hr_masks[0].squeeze(0).detach().cpu().numpy() > 0.0
        save_mask = save_mask.astype(np.uint8)
        res_mask = save_mask > 0
        mask = mask.squeeze().numpy()

        evaluator.update(res_mask, mask)

        # shjo.write_image(
        #     shjo.makedir("./validation_result/") + f"{count}.png", save_mask, colors
        # )

    fgIoU = evaluator.compute_metrics()
    
    # return fgIoU, f1_score
    return fgIoU

class Evaluator:
    def __init__(self):
        self.predictions = []

    def update(self, res_mask, mask):
        # print(res_mask.shape)
        # print(mask.shape)
        # input()

        img_result_dict = get_IandU(res_mask, mask)
        gn = label_count((mask > 0).astype(int))
        pn = label_count(res_mask)
        img_result_dict.update(pred_num=pn, gt_num=gn)
        self.predictions.append(img_result_dict)

    def compute_metrics(self):

        final_i = np.array([x["intersection"] for x in self.predictions])
        final_u = np.array([x["union"] for x in self.predictions])
        final_pn = np.array([x["pred_num"] for x in self.predictions])
        final_gn = np.array([x["gt_num"] for x in self.predictions])

        ii = final_i.sum(axis=0)
        uu = final_u.sum(axis=0)
        iou = ii.astype(float) / (uu.astype(float))

        # pn_save = np.copy(final_pn)
        # gn_save = np.copy(final_gn)
        # pn_save[final_pn == 0] = 1
        # gn_save[final_gn == 0] = 1

        # prec_imwise = final_i.astype(float) / ((pn_save.astype(float)) + 1e-3)
        # recl_imwise = final_i.astype(float) / ((gn_save.astype(float)) + 1e-3)
        # prec_imwise[final_pn == 0] = 0
        # recl_imwise[final_gn == 0] = 0
        
        # prec_imwise = prec_imwise.mean(axis=0)
        # recl_imwise = recl_imwise.mean(axis=0)
        # fscore_imwise = 2 * prec_imwise * recl_imwise / (prec_imwise + recl_imwise)

        # return iou, fscore_imwise
        return iou
    
    def reset(self):
        self.predictions = []

def get_lora(model, dora=False):
    lora_module_names = list()
    for name, module in model.named_modules():
        if "Adapter" in name:
            continue
        if isinstance(module, nn.Linear):
            lora_module_names.append(name)


    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=lora_module_names,
        lora_dropout=0.1,
        bias="none",
        use_dora=dora
    )
    model = get_peft_model(model, lora_config)
    for n, p in model.named_parameters():
            if "Adapter" in n:
                p.requires_grad = True

    return model