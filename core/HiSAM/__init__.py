import torch
import sys
import os
import importlib.util
import importlib
from core.HiSAM.sam1.layers import MaskDecoder as NewMaskDecoder, Block as NewBlock  
from core.HiSAM.sam2.layers import MaskDecoder as NewMaskDecoderSAM2, MultiScaleBlock as AdaptedMultiScaleBlock
from core.HiSAM.tam.layers import RepViTBlock as AdaptedRepViTBlock

from .layers import *
from .utils import *


USE_ADAPTER = os.environ.get("USE_ADAPTER", "false").lower() == "true"

###### HiSAM1
# MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sam1", "modeling")
# sys.path.append(MODEL_DIR) if MODEL_DIR not in sys.path else None

# sys.modules["core.sam1.modeling.mask_decoder"] = importlib.util.module_from_spec(
#     importlib.util.spec_from_file_location("core.sam1.modeling.mask_decoder", os.path.join(MODEL_DIR, "mask_decoder.py"))
# )
# sys.modules["core.sam1.modeling.mask_decoder"].MaskDecoder = NewMaskDecoder  

# importlib.reload(importlib.import_module("core.sam1.modeling.image_encoder"))
# sys.modules["core.sam1.modeling.image_encoder"].Block = NewBlock  

# if USE_ADAPTER:
##### HiSAM2
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sam2", "modeling")
sys.modules["core.sam2.modeling.sam.mask_decoder"] = importlib.util.module_from_spec(
    importlib.util.spec_from_file_location("core.sam2.modeling.sam.mask_decoder", os.path.join(MODEL_DIR, "mask_decoder.py"))
)
sys.modules["core.sam2.modeling.sam.mask_decoder"].MaskDecoder = NewMaskDecoderSAM2

# if not USE_LORA:
importlib.reload(importlib.import_module("core.sam2.modeling.backbones.hieradet"))
sys.modules["core.sam2.modeling.backbones.hieradet"].MultiScaleBlock = AdaptedMultiScaleBlock 

# importlib.reload(importlib.import_module("core.sam1.modeling.image_encoder"))
# sys.modules["core.sam1.modeling.image_encoder"].Block = MultiScaleBlock 

#### HiTAM
importlib.reload(importlib.import_module("core.sam2.modeling.backbones.repvit"))
sys.modules["core.sam2.modeling.backbones.repvit"].RepViTBlock = AdaptedRepViTBlock 

# from core.sam2 import ImageSAM2
# from core.sam1 import ImageSAM1
from core.sam2 import ImageSAM2

from typing import Tuple
from torchvision.transforms.functional import resize, to_pil_image

class HiSAM1(nn.Module):
    def __init__(self, model_name, prompt_embed_dim=256):
        super().__init__()

        self.sam1 = ImageSAM1(pt_path=f"weights/{weight_mapping[model_name]}.pth")
        self.input_size = [1024, 1024]
        self.original_size = [1024, 1024]

        self.image_encoder = self.sam1.sam.image_encoder
        for n, p in self.image_encoder.named_parameters():
            if "Adapter" not in n:
                p.requires_grad = False

        self.prompt_encoder = self.sam1.sam.prompt_encoder

        for p in self.prompt_encoder.parameters():
            p.requires_grad = False

        self.modal_aligner = ModalAligner(prompt_embed_dim, attn_layers=1, prompt_len=12)

        self.mask_decoder = self.sam1.sam.mask_decoder

        self.pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1).cuda()
        self.pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1).cuda()

    def forward(self, input):
        image_embeddings, _ = self.image_encoder(input)
        sparse_emb = self.modal_aligner(image_embeddings)

        up_masks_logits = []
        iou_preds = []
        hr_masks_logits = []
        iou_preds_hr = []

        for curr_embedding, sparse_embeddings in zip(image_embeddings, sparse_emb):
            low_res_masks, high_res_masks, iou_pred, iou_pred_hr = self.mask_decoder(
                image_embeddings=curr_embedding.unsqueeze(0),
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings.unsqueeze(0),
                multimask_output=False
            )
            iou_preds.append(iou_pred)
            iou_preds_hr.append(iou_pred_hr)

            upscaled_masks = self.postprocess_masks(
                low_res_masks,
                input_size=self.input_size,
                original_size=self.original_size,
            )
            high_res_masks = self.postprocess_masks(
                high_res_masks,
                input_size=self.input_size,
                original_size=self.original_size,
            )

            up_masks_logits.append(upscaled_masks)
            hr_masks_logits.append(high_res_masks)

        up_masks_logits = torch.cat(up_masks_logits, dim=0)
        iou_preds = torch.cat(iou_preds, dim=0)
        hr_masks_logits = torch.cat(hr_masks_logits, dim=0)
        iou_preds_hr = torch.cat(iou_preds_hr, dim=0)


        return up_masks_logits, iou_preds, hr_masks_logits, iou_preds_hr
            
    @property
    def device(self):
        return self.pixel_mean.device

    def load(self, pt_path):
        with open(pt_path, "rb") as f:
            state_dict = torch.load(f, map_location="cpu")
        
        if 'model' in state_dict.keys():
            state_dict = state_dict["model"]

        self.load_state_dict(state_dict, strict=False)

    def postprocess_masks(
        self,
        masks: torch.Tensor,
        input_size: Tuple[int, ...],
        original_size: Tuple[int, ...],
    ) -> torch.Tensor:

        masks = F.interpolate(
            masks,
            (self.image_encoder.img_size, self.image_encoder.img_size),
            mode="bilinear",
            align_corners=False,
        )
        masks = masks[..., : input_size[0], : input_size[1]]
        masks = F.interpolate(
            masks, original_size, mode="bilinear", align_corners=False
        )

        return masks

    def preprocess(self, cv_image):
        image = shjo.convert(cv_image, 'bgr2rgb')
        target_size = get_preprocess_shape(image.shape[0], image.shape[1], 1024)

        input_image = np.array(resize(to_pil_image(image), target_size))
        input_image_torch = torch.from_numpy(input_image).to("cuda")
        x = input_image_torch.permute(2, 0, 1).unsqueeze(0)
        self.input_size_inference = x.shape[-2:]

        # Normalize colors
        x = (x - self.pixel_mean) / self.pixel_std

        # Pad
        h, w = x.shape[-2:]
        padh = self.image_encoder.img_size - h
        padw = self.image_encoder.img_size - w
        x = F.pad(x, (0, padw, 0, padh))

        return x

    @torch.no_grad()
    def inference(self, images):
        h, w, _ = images.shape

        images = self.preprocess(images)

        image_embeddings, _ = self.image_encoder(images)
        prompt_embeddings = self.modal_aligner(image_embeddings)

        _, high_res_masks, _, _ = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=prompt_embeddings,
            multimask_output=False,
        )
        
        return self.postprocess(high_res_masks, self.input_size_inference, (h, w))

    def postprocess(self, high_res_masks, input_size, original_size):
        return self.postprocess_masks(high_res_masks, input_size, original_size)

class HiSAM2(nn.Module):
    def __init__(self, model_name, image_size=1024, patch_size=16, prompt_embed_dim=256):
        super().__init__()
        self.input_size = [1024, 1024]
        self.original_size = [1024, 1024]

        # self.sam2 = ImageSAM2(pt_path=f"weights/{weight_mapping[model_name]}.pt")
        # self.sam2 = ImageSAM2(pt_path=f"weights/sam2_hiera_l.pt")
        self.sam2 = ImageSAM2(pt_path=f"weights/{weight_mapping[model_name]}.pt")
        self.image_encoder = self.sam2.sam.image_encoder
        for n, p in self.image_encoder.named_parameters():
            if "Adapter" not in n:
                p.requires_grad = False

        self.prompt_encoder = self.sam2.sam.sam_prompt_encoder

        for p in self.prompt_encoder.parameters():
            p.requires_grad = False

        self.modal_aligner = ModalAligner(prompt_embed_dim, attn_layers=1, prompt_len=12)

        self.mask_decoder = self.sam2.sam.sam_mask_decoder

        self._bb_feat_sizes = [
            (256, 256),
            (128, 128),
            (64, 64),
        ]


    def forward(self, input):
        b, h, w, c = input.shape

        image_embeddings = self.image_encoder(input)

        image_embeddings["backbone_fpn"][0] = self.mask_decoder.conv_s0(
                image_embeddings["backbone_fpn"][0]
            )
        image_embeddings["backbone_fpn"][1] = self.mask_decoder.conv_s1(
            image_embeddings["backbone_fpn"][1]
        )

        feature_maps = image_embeddings["backbone_fpn"][-3 :]
        vision_pos_embeds = image_embeddings["vision_pos_enc"][-3 :]

        vision_feats = [x.flatten(2).permute(2, 0, 1) for x in feature_maps]
        vision_pos_embeds = [x.flatten(2).permute(2, 0, 1) for x in vision_pos_embeds]

        vision_feats[-1] = vision_feats[-1] + self.sam2.sam.no_mem_embed.to(vision_feats[-1].device)
        
        feats = [
            feat.permute(1, 2, 0).view(b, -1, *feat_size)
            for feat, feat_size in zip(vision_feats[::-1], self._bb_feat_sizes[::-1])
        ][::-1]

        image_embeddings, high_res_features = feats[-1], feats[:-1]
        

        up_masks_logits = []
        iou_preds = []
        hr_masks_logits = []
        iou_preds_hr = []

        for img_idx in range(b):
            curr_embeddings = image_embeddings[img_idx].unsqueeze(0)
            curr_features = [feat_level[img_idx].unsqueeze(0) for feat_level in high_res_features]
            sparse_embeddings = self.modal_aligner(curr_embeddings)

            low_res_masks, high_res_masks, iou_pred, iou_pred_hr, _, _ = self.mask_decoder(
                image_embeddings=curr_embeddings,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=None,
                repeat_image=False,
                multimask_output=False,
                high_res_features=curr_features
            )
            iou_preds.append(iou_pred)
            iou_preds_hr.append(iou_pred_hr)

            upscaled_masks = self.postprocess(
                low_res_masks,
                original_size=self.original_size,
            )
            high_res_masks = self.postprocess(
                high_res_masks,
                original_size=self.original_size,
            )

            upscaled_masks = torch.clamp(upscaled_masks, -32.0, 32.0)
            high_res_masks = torch.clamp(high_res_masks, -32.0, 32.0)

            up_masks_logits.append(upscaled_masks)
            hr_masks_logits.append(high_res_masks)

        up_masks_logits = torch.cat(up_masks_logits, dim=0)
        iou_preds = torch.cat(iou_preds, dim=0)
        hr_masks_logits = torch.cat(hr_masks_logits, dim=0)
        iou_preds_hr = torch.cat(iou_preds_hr, dim=0)

        return up_masks_logits, iou_preds, hr_masks_logits, iou_preds_hr


    @torch.no_grad()
    def inference(self, images):
        h, w, c = images.shape
        self.preprocess(images)

        image_embeddings, high_res_feats = self.sam2.get_features()
        high_res_feats = [feat_level for feat_level in high_res_feats]
        prompt_embeddings = self.modal_aligner(image_embeddings)

        low_res_masks, high_res_masks, _, _, _, _ = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.prompt_encoder.get_dense_pe(),
            high_res_features=high_res_feats,
            sparse_prompt_embeddings=prompt_embeddings,
            dense_prompt_embeddings=None,
            repeat_image=False,
            multimask_output=False,
        )
        # return self.postprocess(high_res_masks, (h,w))
        return self.postprocess(low_res_masks, (h,w))

    def postprocess(self, high_res_masks, original_size):
        return self.sam2.mask_predictor._transforms.postprocess_masks(high_res_masks, original_size)
    
    def preprocess(self, image):
        return self.sam2.set_image(image)
    
    def load(self, pt_path):
        with open(pt_path, "rb") as f:
            state_dict = torch.load(f, map_location="cpu")
        
        if 'model' in state_dict.keys():
            state_dict = state_dict["model"]

        new_state_dict = {}
        for old_key, value in state_dict.items():

            new_key = old_key.replace(".image_encoder.", ".")
            new_key = new_key.replace(".mask_decoder.", ".")
            new_state_dict[new_key] = value

        self.load_state_dict(new_state_dict, strict=False)


class HiTAM(nn.Module):
    def __init__(self, model_name, image_size=1024, patch_size=16, prompt_embed_dim=256):
        super().__init__()
        self.input_size = [1024, 1024]
        self.original_size = [1024, 1024]

        # self.sam2 = ImageSAM2(pt_path=f"weights/{weight_mapping[model_name]}.pt")
        # self.sam2 = ImageSAM2(pt_path=f"weights/sam2_hiera_l.pt")
        self.sam2 = ImageSAM2(pt_path=f"weights/edgetam.pt")
        self.image_encoder = self.sam2.sam.image_encoder
        for n, p in self.image_encoder.named_parameters():
            if "Adapter" not in n:
                p.requires_grad = False

        self.prompt_encoder = self.sam2.sam.sam_prompt_encoder

        for p in self.prompt_encoder.parameters():
            p.requires_grad = False

        self.modal_aligner = ModalAligner(prompt_embed_dim, attn_layers=1, prompt_len=12)

        self.mask_decoder = self.sam2.sam.sam_mask_decoder

        self._bb_feat_sizes = [
            (256, 256),
            (128, 128),
            (64, 64),
        ]


    def forward(self, input):
        b, h, w, c = input.shape

        image_embeddings = self.image_encoder(input)

        image_embeddings["backbone_fpn"][0] = self.mask_decoder.conv_s0(
                image_embeddings["backbone_fpn"][0]
            )
        image_embeddings["backbone_fpn"][1] = self.mask_decoder.conv_s1(
            image_embeddings["backbone_fpn"][1]
        )

        feature_maps = image_embeddings["backbone_fpn"][-3 :]
        vision_pos_embeds = image_embeddings["vision_pos_enc"][-3 :]

        vision_feats = [x.flatten(2).permute(2, 0, 1) for x in feature_maps]
        vision_pos_embeds = [x.flatten(2).permute(2, 0, 1) for x in vision_pos_embeds]

        vision_feats[-1] = vision_feats[-1] + self.sam2.sam.no_mem_embed.to(vision_feats[-1].device)
        
        feats = [
            feat.permute(1, 2, 0).view(b, -1, *feat_size)
            for feat, feat_size in zip(vision_feats[::-1], self._bb_feat_sizes[::-1])
        ][::-1]

        image_embeddings, high_res_features = feats[-1], feats[:-1]
        

        up_masks_logits = []
        iou_preds = []
        hr_masks_logits = []
        iou_preds_hr = []

        for img_idx in range(b):
            curr_embeddings = image_embeddings[img_idx].unsqueeze(0)
            curr_features = [feat_level[img_idx].unsqueeze(0) for feat_level in high_res_features]
            sparse_embeddings = self.modal_aligner(curr_embeddings)

            low_res_masks, high_res_masks, iou_pred, iou_pred_hr, _, _ = self.mask_decoder(
                image_embeddings=curr_embeddings,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=None,
                repeat_image=False,
                multimask_output=False,
                high_res_features=curr_features
            )
            iou_preds.append(iou_pred)
            iou_preds_hr.append(iou_pred_hr)

            upscaled_masks = self.postprocess(
                low_res_masks,
                original_size=self.original_size,
            )
            high_res_masks = self.postprocess(
                high_res_masks,
                original_size=self.original_size,
            )

            upscaled_masks = torch.clamp(upscaled_masks, -32.0, 32.0)
            high_res_masks = torch.clamp(high_res_masks, -32.0, 32.0)

            up_masks_logits.append(upscaled_masks)
            hr_masks_logits.append(high_res_masks)

        up_masks_logits = torch.cat(up_masks_logits, dim=0)
        iou_preds = torch.cat(iou_preds, dim=0)
        hr_masks_logits = torch.cat(hr_masks_logits, dim=0)
        iou_preds_hr = torch.cat(iou_preds_hr, dim=0)

        return up_masks_logits, iou_preds, hr_masks_logits, iou_preds_hr


    @torch.no_grad()
    def inference(self, images):
        h, w, c = images.shape
        self.preprocess(images)

        image_embeddings, high_res_feats = self.sam2.get_features()
        high_res_feats = [feat_level for feat_level in high_res_feats]
        prompt_embeddings = self.modal_aligner(image_embeddings)

        _, high_res_masks, _, _, _, _ = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.prompt_encoder.get_dense_pe(),
            high_res_features=high_res_feats,
            sparse_prompt_embeddings=prompt_embeddings,
            dense_prompt_embeddings=None,
            repeat_image=False,
            multimask_output=False,
        )
        return self.postprocess(high_res_masks, (h,w))

    def postprocess(self, high_res_masks, original_size):
        return self.sam2.mask_predictor._transforms.postprocess_masks(high_res_masks, original_size)
    
    def preprocess(self, image):
        return self.sam2.set_image(image)
    
    def load(self, pt_path):
        with open(pt_path, "rb") as f:
            state_dict = torch.load(f, map_location="cpu")
        
        if 'model' in state_dict.keys():
            state_dict = state_dict["model"]

        new_state_dict = {}
        for old_key, value in state_dict.items():

            new_key = old_key.replace(".image_encoder.", ".")
            new_key = new_key.replace(".mask_decoder.", ".")
            new_state_dict[new_key] = value

        self.load_state_dict(new_state_dict, strict=False)