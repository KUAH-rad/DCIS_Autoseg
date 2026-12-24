# Copyright (C) 2024 * Ltd. All rights reserved.
# author: Sanghyun Jo <shjo.april@gmail.com>

import cv2
import torch
import numpy as np
import sanghyunjo as shjo

from hydra import initialize_config_module
initialize_config_module("core.sam2.configs", version_base="1.2")

from .build_sam import build_sam2, build_sam2_video_predictor
from .sam2_image_predictor import SAM2ImagePredictor

class ImageSAM2:
    def __init__(self, pt_path, device=torch.device('cuda:0')):
        self.sam = build_sam2(shjo.basename(pt_path, replace_ext='.yaml'), pt_path, device)
        self.mask_predictor = SAM2ImagePredictor(self.sam)

    def set_image(self, image):
        image = shjo.convert(image, 'bgr2rgb')
        self.mask_predictor.set_image(image.copy())
    
    """
    box = [115, 268, 1566, 2851]
    point_coords = [(100, 200), (300, 400)]
    point_labels = [1, 0] # 1: foreground, 0: background
    """
    def predict(self, box=[], point_coords=[], point_labels=[], mask_input=None):
        input_dict = {}

        if len(box) > 0: 
            input_dict['box'] = np.asarray([box])
        
        if len(point_coords):
            input_dict['point_coords'] = np.asarray(point_coords, dtype=np.int32)
            input_dict['point_labels'] = np.asarray(point_labels, dtype=np.int32)
        
        if mask_input is not None:
            input_dict['mask_input'] = np.asarray([mask_input])
        
        masks, scores, logits = self.mask_predictor.predict(
            multimask_output=True,
            **input_dict
        )

        sorted_indices = np.argsort(scores)[::-1]
        masks = masks[sorted_indices]
        scores = scores[sorted_indices]
        logits = logits[sorted_indices]

        return masks[0].astype(np.uint8)
    
    def get_features(self):
        return self.mask_predictor._features['image_embed'], self.mask_predictor._features['high_res_feats']


class VideoSAM2:
    def __init__(self, pt_path, device=torch.device('cuda:0')):
        self.mask_predictor = build_sam2_video_predictor(shjo.basename(pt_path.replace('.pt', '.yaml')), pt_path, device)
        self.num_object = 0

    def set_video(self, video_path):
        # video path can be mp4 file path, for directory for image sequence
        self.inference_state = self.mask_predictor.init_state(video_path=video_path)

    """
    box = [115, 268, 1566, 2851]
    point_coords = [(100, 200), (300, 400)]
    point_labels = [1, 0] # 1: foreground, 0: background
    mask_input = np.ndarrray, shape(h,w), binary
    """
    def add_object(self, box=[], point_coords=[], point_labels=[], mask_input=None, frame_idx=0):
        self.num_object += 1
        input_dict = {}
        if len(box) > 0: 
            input_dict['box'] = np.asarray([box], dtype=np.float32)
        
        if len(point_coords):
            input_dict['points'] = np.asarray(point_coords, dtype=np.int32)
            input_dict['labels'] = np.asarray(point_labels, dtype=np.int32)
        
        if mask_input is not None:
            self.mask_predictor.add_new_mask(self.inference_state, frame_idx=frame_idx, obj_id=self.num_object, mask=mask_input)
        
        if len(box) > 0 or len(point_coords) > 0:
            self.mask_predictor.add_new_points_or_box(self.inference_state, frame_idx=frame_idx, obj_id=self.num_object, **input_dict)


    def predict(self):
        video_segments = []
        for out_frame_idx, out_obj_ids, out_mask_logits in self.mask_predictor.propagate_in_video(self.inference_state):
            new_mask = np.zeros_like(out_mask_logits[0][0].cpu().numpy()).astype(np.uint8)
            for i, obj_id in enumerate(out_obj_ids):
                new_mask[out_mask_logits[i][0].cpu().numpy() > 0] = obj_id
            video_segments.append(new_mask)

        return video_segments
    
    def get_features(self):
        return self.mask_predictor._features['image_embed'], self.mask_predictor._features['high_res_feats']
