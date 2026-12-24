import torch
from torch import nn
from timm.layers import SqueezeExcite
import torch.utils.checkpoint as cp
from .utils import *


# class RepViTBlock(nn.Module):
#     def __init__(self, in_dim, mlp_ratio, kernel_size, use_se, act_layer, legacy=False):
#         super(RepViTBlock, self).__init__()
        
#         self.space_conv_Adapter = ConvAdapter(in_dim, skip_connect=True)
#         self.mlp_conv_Adapter = ConvAdapter(in_dim, skip_connect=False)

#         self.token_mixer = RepVggDw(in_dim, kernel_size, legacy)
#         self.se = SqueezeExcite(in_dim, 0.25) if use_se else nn.Identity()
#         self.channel_mixer = RepVitMlp(in_dim, in_dim * mlp_ratio, act_layer)

#     def forward(self, x):
#         x = self.token_mixer(x)
#         x = self.se(x)
#         x = self.space_conv_Adapter(x)
#         identity = x
#         identity = self.mlp_conv_Adapter(identity)
#         x = self.channel_mixer(x)
#         return identity + x


class RepViTBlock(nn.Module):
    def __init__(self, in_dim: int, mlp_ratio: float, kernel_size: int, use_se: bool,
                 act_layer=nn.GELU, legacy: bool = False,
                 adapter_bottleneck_ratio: float = 0.25,
                 scale: float = 0.5): # Transformer Block 처럼 scale 파라미터 추가
        super(RepViTBlock, self).__init__()
        
        self.scale = scale # MLP 어댑터 출력을 위한 스케일 값 저장

        # ConvAdapter 인스턴스화 (Transformer Block의 Adapter 설정과 유사하게)
        self.space_conv_Adapter = ConvAdapter(in_dim,
                                              bottleneck_ratio=adapter_bottleneck_ratio,
                                              act_layer=act_layer,
                                              skip_connect=True) # Space Adapter는 내부 skip 사용
        self.mlp_conv_Adapter = ConvAdapter(in_dim,
                                            bottleneck_ratio=adapter_bottleneck_ratio,
                                            act_layer=act_layer,
                                            skip_connect=False) # MLP Adapter는 브랜치 출력만 (외부에서 skip과 결합)

        self.token_mixer = RepVggDw(in_dim, kernel_size, legacy)
        self.se = SqueezeExcite(in_dim, 0.25, act_layer=act_layer) if use_se else nn.Identity()
        
        mlp_hidden_dim = int(in_dim * mlp_ratio)
        self.channel_mixer = RepVitMlp(in_dim, mlp_hidden_dim, act_layer)

    def forward(self, x_input: torch.Tensor) -> torch.Tensor:
        x = cp.checkpoint(self.token_mixer, x_input, use_reentrant=False)
        
        x = self.se(x)
        x = self.space_conv_Adapter(x)
        shortcut = x
        x = x
        
        channel_mixer_output = cp.checkpoint(self.channel_mixer, x, use_reentrant=False)
        mlp_adapter_branch = self.mlp_conv_Adapter(x)
        output = shortcut + channel_mixer_output + self.scale * mlp_adapter_branch
        
        return output

# class RepViTBlock(nn.Module):
#     def __init__(self, in_dim: int, mlp_ratio: float, kernel_size: int, use_se: bool,
#                  act_layer=nn.GELU, legacy: bool = False,
#                  adapter_bottleneck_ratio: float = 0.25,
#                  scale: float = 0.5): # Transformer Block 처럼 scale 파라미터 추가
#         super(RepViTBlock, self).__init__()
        
#         self.scale = scale
#         self.space_conv_Adapter = ConvAdapter(in_dim,
#                                               bottleneck_ratio=adapter_bottleneck_ratio,
#                                               act_layer=act_layer,
#                                               skip_connect=True)
#         self.mlp_conv_Adapter = ConvAdapter(in_dim,
#                                             bottleneck_ratio=adapter_bottleneck_ratio,
#                                             act_layer=act_layer,
#                                             skip_connect=False)

#         self.token_mixer = RepVggDw(in_dim, kernel_size, legacy)
#         self.se = SqueezeExcite(in_dim, 0.25, act_layer=act_layer) if use_se else nn.Identity()
        
#         mlp_hidden_dim = int(in_dim * mlp_ratio)
#         self.channel_mixer = RepVitMlp(in_dim, mlp_hidden_dim, act_layer)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         shortcut = x
#         x = cp.checkpoint(self.token_mixer, x, use_reentrant=False)
        
#         x = self.se(x) 
#         x = self.space_conv_Adapter(x)
        
#         x = x + shortcut
        
#         shortcut = x
#         x = cp.checkpoint(self.channel_mixer, x, use_reentrant=False)
#         output = x + self.scale * self.mlp_conv_Adapter(shortcut)
        
#         return output