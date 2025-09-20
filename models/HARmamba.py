import sys 
import os 
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from torch import Tensor
from typing import Optional

from functools import partial
from einops import rearrange
from timm.models.layers import DropPath
import math

from metric import GetFeatureMapSize,get_classes,get_data_size
from MAMBA.BiMamba import MambaBlock, MambaConfig,  RMSNorm
from configs import args
from einops import rearrange, repeat


class PatchEmbedding(nn.Module):
    """将可穿戴传感器数据流转换为patch嵌入"""
    def __init__(self, in_channels=1, patch_size=16, d_model=64, drop_ratio=0.1):
        super().__init__()
        self.patch_size = patch_size
        # 修改投影层的设计
        self.projection = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=patch_size, stride=patch_size),
            nn.Dropout(drop_ratio)
        )
        
    def forward(self, x):
        # x shape: [B, C, T] 其中 C 是通道数，T 是时间步长
        x = self.projection(x)
        return x




class Block(nn.Module):
    def __init__(
        self, config, mixer_cls, 
        norm_cls=nn.LayerNorm, 
        fused_add_norm=False, 
        residual_in_fp32=False,
        drop_path=0.,
    ):
        """
        Simple block wrapping a mixer class with LayerNorm/RMSNorm and residual connection"

        This Block has a slightly different structure compared to a regular
        prenorm Transformer block.
        The standard block is: LN -> MHA/MLP -> Add.
        [Ref: https://arxiv.org/abs/2002.04745]
        Here we have: Add -> LN -> Mixer, returning both
        the hidden_states (output of the mixer) and the residual.
        This is purely for performance reasons, as we can fuse add and LayerNorm.
        The residual needs to be provided (except for the very first block).
        """
        super().__init__()
        self.residual_in_fp32   = residual_in_fp32
        self.fused_add_norm     = fused_add_norm
        self.mixer              = mixer_cls(config)
        self.norm               = norm_cls(config.d_model)
        self.drop_path          = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import fails"
            assert isinstance(
                self.norm, (nn.LayerNorm, RMSNorm)
            ), "Only LayerNorm and RMSNorm are supported for fused_add_norm"

    def forward(
        self, hidden_states: Tensor, residual: Optional[Tensor] = None, inference_params=None
    ):
        r"""Pass the input through the encoder layer.

        Args:
            hidden_states: the sequence to the encoder layer (required).
            residual: hidden_states = Mixer(LN(residual))
        """
        if residual is None:
            residual = hidden_states
        else:
            residual = residual + self.drop_path(hidden_states)
        
        hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
        if self.residual_in_fp32:
            residual = residual.to(torch.float32)

        hidden_states = self.mixer(hidden_states)
        return hidden_states, residual



def create_block(
    config,
    ssm_cfg         =   None,
    norm_epsilon    =   1e-5,
    drop_path       =   0.,
    rms_norm        =   False,
    residual_in_fp32=   False,
    fused_add_norm  =   False,
    layer_idx       =   None,
):
    if ssm_cfg is None:
        ssm_cfg     = {}
    mixer_cls       = MambaBlock
    norm_cls        = partial(
        nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon
    )
    block = Block(
        config,
        mixer_cls,
        norm_cls=norm_cls,
        drop_path=drop_path,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
    )
    block.layer_idx = layer_idx
    return block



class HAR_MAMBA(nn.Module):
    def __init__(self, 
                  data_name,
                  patch_size            =   4,
                  ssm_cfg               =   None,
                  norm_epsilon: float   =   1e-5,
                  rms_norm              =   True,
                  residual_in_fp32      =   False,
                  mamba_layers          =   12,
                  fused_add_norm        =   False,
                  use_cuda              =   True,
                  drop_out              =  0.1
                  ):
        
        super(HAR_MAMBA, self).__init__()        
        self.fused_add_norm     =   fused_add_norm
        self.residual_in_fp32   =   residual_in_fp32
        
        self.d_model        = get_data_size(data_name,is_sup=True)[-1]
        self.linear_proj    = nn.Linear(self.d_model, self.d_model)
        self.pos_embed      = nn.Parameter(torch.zeros(1, 256, self.d_model))
        self.patch_embed    = PatchEmbedding(
            in_channels=self.d_model,
            patch_size=patch_size,
            d_model=self.d_model
        )
        self.class_token    = nn.Parameter(torch.randn(1, 1, self.d_model))
        self.pos_embed      = nn.Parameter(torch.randn(1, 256 + 1, self.d_model))  # +1 for class token
        self.norm           = RMSNorm(self.d_model)
        config                      = MambaConfig(d_model=self.d_model, n_layers=1,use_cuda=use_cuda)
        self.mambas                 = nn.ModuleList(
            [
                create_block(
                    config,
                    ssm_cfg             =   ssm_cfg,
                    norm_epsilon        =   norm_epsilon,
                    rms_norm            =   rms_norm,
                    residual_in_fp32    =   residual_in_fp32,
                    fused_add_norm      =   fused_add_norm,
                    layer_idx           =   i,
                )
                for i in range(mamba_layers)
            ]
        )
        self.norm_f             = (nn.LayerNorm if not rms_norm else RMSNorm)(
                                    self.d_model, eps=norm_epsilon
                                    )
        self.dropout            = nn.Dropout(drop_out)
        self.FC                 = nn.Linear( self.d_model, get_classes(data_name))


        
    def forward(self, x, inference_params=None):
        # 输入预处理
        x = rearrange(x, 'b s t c -> b t (c s)')
        x = self.linear_proj(x)
        # rev_norm
        mean_enc = x.mean(1, keepdim=True).detach()
        x = x - mean_enc
        std_enc = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x = x / std_enc

        x = rearrange(x, 'b t d -> b d t')
        x = self.patch_embed(x)  # (B, L, D)
        # x = self.rev_norm(x)
        x = rearrange(x, 'b d t -> b t d')
        # 添加class token
        B, L, D = x.shape
        # print(x.shape)
        # class_token = repeat(self.class_token, '1 1 d -> b 1 d', b=B)
        # x = torch.cat([x,class_token], dim=1)  # (B, L+1, D)
        
        # 添加位置编码
        x = x + self.pos_embed[:, :(L)]

        # 调整维度处理
        hidden_states = x  # (B, L+1, D)
        residual = None

        # Mamba层处理
        for i in range(len(self.mambas)):
            hidden_states, residual = self.mambas[i](
                hidden_states, residual
            )

        # 仅使用class token进行分类
        # cls_output = hidden_states[:, -1, :]  # 取出最后一个位置的输出
        out = self.FC(torch.mean(hidden_states, dim=1))
        # out = self.FC(self.dropout(self.norm(cls_output)))
        return out



