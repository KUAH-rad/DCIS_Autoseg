import torch

import torch.nn.functional as F

import numpy as np
import sanghyunjo as shjo

from tqdm import tqdm

from PIL import Image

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
    count = 0

    for image, mask in tqdm(test_loader, desc=f"Validation"):
        count += 1

        with torch.no_grad():
            hr_masks = model.inference(image.squeeze(0).numpy())

        if count < 5:
            save_image = hr_masks[0].squeeze(0).detach().cpu().numpy() > 0.0
            save_image = save_image.astype(np.uint8)
            save_image = Image.fromarray(save_image.astype(np.uint8)).convert('P')
            save_image.putpalette(colors)

        save_mask = hr_masks[0].squeeze(0).detach().cpu().numpy() > 0.0
        save_mask = save_mask.astype(np.uint8)
        res_mask = save_mask > 0
        mask = mask.squeeze().numpy()

        evaluator.update(res_mask, mask)

        shjo.write_image(
            shjo.makedir("./validation_result/") + f"{count}.png", save_mask, colors
        )

    fgIoU, f1_score = evaluator.compute_metrics()
    
    return fgIoU, f1_score

class Evaluator:
    def __init__(self):
        self.predictions = []

    def update(self, res_mask, mask):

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

        pn_save = np.copy(final_pn)
        gn_save = np.copy(final_gn)
        pn_save[final_pn == 0] = 1
        gn_save[final_gn == 0] = 1

        prec_imwise = final_i.astype(float) / (pn_save.astype(float))
        recl_imwise = final_i.astype(float) / (gn_save.astype(float))
        prec_imwise[final_pn == 0] = 0
        recl_imwise[final_gn == 0] = 0
        
        prec_imwise = prec_imwise.mean(axis=0)
        recl_imwise = recl_imwise.mean(axis=0)
        fscore_imwise = 2 * prec_imwise * recl_imwise / (prec_imwise + recl_imwise)

        return iou, fscore_imwise
    
    def reset(self):
        self.predictions = []