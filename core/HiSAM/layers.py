import torch

from torch import nn
from torch.nn import functional as F

from einops import rearrange
from typing import Type

import numpy as np
import random


class AttentionBlock(nn.Module):
    def __init__(self, output_dim, nhead, dropout: float = 0.1):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(
            output_dim, nhead, dropout=dropout, batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(output_dim)

        self.cross_attn = nn.MultiheadAttention(
            output_dim, nhead, dropout=dropout, batch_first=True
        )
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(output_dim)

        self.ffn = nn.Sequential(
            nn.Linear(output_dim, output_dim * 4),
            nn.GELU(),
            nn.Linear(output_dim * 4, output_dim),
        )
        self.dropout3 = nn.Dropout(dropout)

    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward(self, sparse_embeddings, image_embeddings):
        sparse_embeddings = sparse_embeddings + self.dropout1(
            self.self_attn(
                query=sparse_embeddings, key=sparse_embeddings, value=sparse_embeddings
            )[0]
        )
        sparse_embeddings = self.norm1(sparse_embeddings)
        sparse_embeddings = sparse_embeddings + self.dropout2(
            self.cross_attn(
                query=sparse_embeddings,
                key=rearrange(image_embeddings, "b c h w -> b (h w) c"),
                value=rearrange(image_embeddings, "b c h w -> b (h w) c"),
            )[0]
        )
        sparse_embeddings = sparse_embeddings + self.dropout3(
            self.ffn(self.norm2(sparse_embeddings))
        )

        return sparse_embeddings


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class Adapter(nn.Module):
    def __init__(
        self, D_features, q_pool=None, mlp_ratio=0.25, act_layer=nn.GELU, skip_connect=True
    ):
        super().__init__()

        self.skip_connect = skip_connect
        D_hidden_features = int(D_features * mlp_ratio)
        self.act = act_layer()
        mul = 2 if q_pool else 1
        self.D_fc1 = nn.Linear(D_features * mul, D_hidden_features)
        self.D_fc2 = nn.Linear(D_hidden_features, D_features * mul)

    def forward(self, x):
        # x is (BT, HW+1, D)
        xs = self.D_fc1(x)
        xs = self.act(xs)
        xs = self.D_fc2(xs)
        if self.skip_connect:
            x = x + xs
        else:
            x = xs
        return x

class ModalAligner(nn.Module):
    def __init__(
        self,
        transformer_dim: int,
        act: Type[nn.Module] = nn.GELU,
        nhead: int = 8,
        dropout: float = 0.1,
        attn_layers: int = 1,
        prompt_len: int = 12,
    ) -> None:
        super().__init__()

        self.prompt_len = prompt_len
        self.conv = nn.Sequential(
            nn.Conv2d(
                transformer_dim, self.prompt_len, kernel_size=3, padding=1, bias=False
            ),
            act(),
            nn.Conv2d(
                self.prompt_len, self.prompt_len, kernel_size=3, padding=1, bias=False
            ),
            act(),
            nn.Conv2d(
                self.prompt_len, self.prompt_len, kernel_size=3, padding=1, bias=False
            ),
            act(),
            nn.Conv2d(
                self.prompt_len, self.prompt_len, kernel_size=3, padding=1, bias=False
            ),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
        self.transformer_layers = nn.ModuleList(
            [
                AttentionBlock(transformer_dim, nhead, dropout)
                for _ in range(attn_layers)
            ]
        )

    def forward(self, image_embeddings: torch.Tensor) -> torch.Tensor:

        bs, c, h, w = image_embeddings.shape
        spatial_attention = self.conv(image_embeddings)  # bs, len, 64, 64
        spatial_attention = spatial_attention.reshape(bs, self.prompt_len, -1)
        spatial_attention = F.sigmoid(spatial_attention)[..., None]  # bs, len, h*w, 1
        feat = image_embeddings.reshape(bs, c, -1).permute(0, 2, 1)[
            :, None, ...
        ]  # bs, 1, h*w, c

        sparse_embeddings = (feat * spatial_attention).mean(dim=2)  # bs, len, c

        for layer in self.transformer_layers:
            sparse_embeddings = layer(sparse_embeddings, image_embeddings)
        return sparse_embeddings