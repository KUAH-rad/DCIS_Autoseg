import torch
from torch import nn
import torch.utils.checkpoint as cp
import torch.nn.functional as F

from typing import Optional, Tuple, Type, List

from ..layers import Adapter

# from ...sam1.modeling.common import MLPBlock, LayerNorm2d
# from ...sam1.modeling.mask_decoder import MLP
from .utils import MLP, MLPBlock, LayerNorm2d

class Block(nn.Module):
    """Transformer blocks with support of window attention and residual propagation blocks"""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        act_layer: Type[nn.Module] = nn.GELU,
        use_rel_pos: bool = False,
        rel_pos_zero_init: bool = True,
        window_size: int = 0,
        input_size: Optional[Tuple[int, int]] = None,
        scale: float = 0.5,
    ) -> None:
        """
        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of attention heads in each ViT block.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool): If True, add a learnable bias to query, key, value.
            norm_layer (nn.Module): Normalization layer.
            act_layer (nn.Module): Activation layer.
            use_rel_pos (bool): If True, add relative positional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            window_size (int): Window size for window attention blocks. If it equals 0, then
                use global attention.
            input_size (tuple(int, int) or None): Input resolution for calculating the relative
                positional parameter size.
        """
        super().__init__()

        from ...sam1.modeling import image_encoder
        self.image_encoder = image_encoder

        self.norm1 = norm_layer(dim)
        self.attn = self.image_encoder.Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            use_rel_pos=use_rel_pos,
            rel_pos_zero_init=rel_pos_zero_init,
            input_size=input_size if window_size == 0 else (window_size, window_size),
        )

        # modify (add adapter)
        self.Space_Adapter = Adapter(dim)
        self.scale = scale
        self.MLP_Adapter = Adapter(dim, skip_connect=False)
        ##############
        
        self.norm2 = norm_layer(dim)
        self.mlp = MLPBlock(embedding_dim=dim, mlp_dim=int(dim * mlp_ratio), act=act_layer)

        self.window_size = window_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        # Window partition
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = self.image_encoder.window_partition(x, self.window_size)
        
        # modify (add gradient checkpoint)
        x = cp.checkpoint(self.attn, x)
        # modify (add adapter)
        x = self.Space_Adapter(x)
        ##############

        if self.window_size > 0:
            x = self.image_encoder.window_unpartition(x, self.window_size, pad_hw, (H, W))
        x = shortcut + x

        shortcut = x
        x = self.norm2(x)
        # x = x + self.mlp(self.norm2(x))
        # modify (add gradient checkpoint)
        # modify (add adapter)
        x = shortcut + cp.checkpoint(self.mlp, x) + self.scale * self.MLP_Adapter(x)
        ##############

        return x
    
class MaskDecoder(nn.Module):
    def __init__(
        self,
        *,
        transformer_dim: int,
        transformer: nn.Module,
        num_multimask_outputs: int = 3,
        activation: Type[nn.Module] = nn.GELU,
        iou_head_depth: int = 3,
        iou_head_hidden_dim: int = 256,
    ) -> None:
        """
        Predicts masks given an image and prompt embeddings, using a
        transformer architecture.

        Arguments:
          transformer_dim (int): the channel dimension of the transformer
          transformer (nn.Module): the transformer used to predict masks
          num_multimask_outputs (int): the number of masks to predict
            when disambiguating masks
          activation (nn.Module): the type of activation to use when
            upscaling masks
          iou_head_depth (int): the depth of the MLP used to predict
            mask quality
          iou_head_hidden_dim (int): the hidden dimension of the MLP
            used to predict mask quality
        """
        super().__init__()
        self.transformer_dim = transformer_dim
        self.transformer = transformer

        self.num_multimask_outputs = num_multimask_outputs

        self.iou_token = nn.Embedding(1, transformer_dim)
        self.num_mask_tokens = num_multimask_outputs + 1
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)

        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(transformer_dim, transformer_dim // 4, kernel_size=2, stride=2),
            LayerNorm2d(transformer_dim // 4),
            activation(),
            nn.ConvTranspose2d(transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2),
            activation(),
        )
        self.output_hypernetworks_mlps = nn.ModuleList(
            [
                MLP(transformer_dim, transformer_dim, transformer_dim // 8, 3)
                for i in range(self.num_mask_tokens)
            ]
        )

        self.iou_prediction_head = MLP(
            transformer_dim, iou_head_hidden_dim, self.num_mask_tokens, iou_head_depth
        )

        # modify (add for high res mask)
        self.output_upscaling_hr = nn.Sequential(
            nn.ConvTranspose2d(
                transformer_dim // 8, transformer_dim // 16, kernel_size=2, stride=2
            ),
            LayerNorm2d(transformer_dim // 16),
            activation(),
            nn.ConvTranspose2d(
                transformer_dim // 16, transformer_dim // 16, kernel_size=2, stride=2
            ),
            LayerNorm2d(transformer_dim // 16),
            activation(),
            nn.Conv2d(
                transformer_dim // 16, transformer_dim // 16, kernel_size=3, padding=1
            ),
            LayerNorm2d(transformer_dim // 16),
            activation(),
            nn.Conv2d(
                transformer_dim // 16, transformer_dim // 16, kernel_size=3, padding=1
            ),
            LayerNorm2d(transformer_dim // 16),
            activation(),
            nn.Conv2d(
                transformer_dim // 16, transformer_dim // 16, kernel_size=3, padding=1
            ),
            LayerNorm2d(transformer_dim // 16),
            activation(),
            nn.Conv2d(
                transformer_dim // 16, transformer_dim // 16, kernel_size=3, padding=1
            ),
            activation(),
        )
        self.output_hypernetworks_mlps_hr = MLP(
            transformer_dim, transformer_dim, transformer_dim // 16, 3
        )
        self.iou_prediction_head_hr = MLP(
            transformer_dim, iou_head_hidden_dim, 1, iou_head_depth
        )
        ##############

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor = None,
        multimask_output: bool = False,
        # hq_token_only: bool,
        # interm_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict masks given image and prompt embeddings.

        Arguments:
          image_embeddings (torch.Tensor): the embeddings from the image encoder
          image_pe (torch.Tensor): positional encoding with the shape of image_embeddings
          sparse_prompt_embeddings (torch.Tensor): the embeddings of the points and boxes
          dense_prompt_embeddings (torch.Tensor): the embeddings of the mask inputs
          multimask_output (bool): Whether to return multiple masks or a single
            mask.

        Returns:
          torch.Tensor: batched predicted masks
          torch.Tensor: batched predictions of mask quality
        """
        masks, hr_masks, iou_pred, iou_pred_hr = self.predict_masks(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
        )

        # Select the correct mask or masks for output
        if multimask_output:
            mask_slice = slice(1, None)
        else:
            mask_slice = slice(0, 1)
        masks = masks[:, mask_slice, :, :]
        iou_pred = iou_pred[:, mask_slice]

        # modify (add for high res mask)
        hr_masks = hr_masks[:, mask_slice, :, :]
        ##############

        # Prepare output
        return masks, hr_masks, iou_pred, iou_pred_hr

    def predict_masks(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicts masks. See 'forward' for more details."""
        # Concatenate output tokens
        output_tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(sparse_prompt_embeddings.size(0), -1, -1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        # Expand per-image data in batch direction to be per-mask
        src = torch.repeat_interleave(image_embeddings, tokens.shape[0], dim=0)
        if dense_prompt_embeddings is not None:
            src = src + dense_prompt_embeddings
        pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        b, c, h, w = src.shape

        # Run the transformer
        hs, src = self.transformer(src, pos_src, tokens)
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1 : (1 + self.num_mask_tokens), :]

        # Upscale mask embeddings and predict masks using the mask tokens
        src = src.transpose(1, 2).view(b, c, h, w)
        upscaled_embedding = self.output_upscaling(src)
        hyper_in_list: List[torch.Tensor] = []
        for i in range(self.num_mask_tokens):
            hyper_in_list.append(self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :]))
        hyper_in = torch.stack(hyper_in_list, dim=1)
        b, c, h, w = upscaled_embedding.shape
        masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)

        # modify (add for high res mask)
        upscaled_embedding = self.output_upscaling_hr(upscaled_embedding)
        hyper_in_hr = self.output_hypernetworks_mlps_hr(mask_tokens_out[:, 0, :])
        b, c, h, w = upscaled_embedding.shape
        hr_masks = (hyper_in_hr @ upscaled_embedding.view(b, c, h * w)).view(
            b, -1, h, w
        )  # (1,1,1024,1024)
        ##############

        # Generate mask quality predictions
        iou_pred = self.iou_prediction_head(iou_token_out)

        # modify (add for high res mask)
        iou_pred_hr = self.iou_prediction_head_hr(iou_token_out)  # (1, 1)
        ##############

        return masks, hr_masks, iou_pred, iou_pred_hr