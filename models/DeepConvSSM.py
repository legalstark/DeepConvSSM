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

from metric import GetFeatureMapSize,get_classes
from MAMBA.mamba_stfusion import STMambaBlock, MambaConfig, RMSNorm
from configs import args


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
    mixer_cls       = STMambaBlock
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


class DeepConvSSM(nn.Module):
    #DeepConvMamba with maxpooling, valida what the max pooling operation play the role.
    def __init__(self, 
                  data_name,
                  conv_layers           =   4,
                  fix_channel           =   16, 
                  kernel_size           =   5,
                  pooling_size          =   2,
                  pos_p                 =   0.,
                  cls_p                 =   0.75,
                  #   embedding_dim         =   16,
                  ssm_cfg               =   None,
                  initializer_cfg       =   None,
                  norm_epsilon: float   =   1e-5,
                  rms_norm              =   True,
                  residual_in_fp32      =   False,
                  if_abs_pos_embed      =   False,
                  mamba_layers          =   2,
                  fused_add_norm        =   False,
                  Modeling_type         =   args.modeling_type,
                  use_cuda              =   True,
                  dtype                 =   torch.float,
                  if_out                =   False
                  ):
        
        super(DeepConvSSM, self).__init__()        
        self.Modeling_type      =   Modeling_type
        self.fused_add_norm     =   fused_add_norm
        self.residual_in_fp32   =   residual_in_fp32
        self.Encoder            = nn.Sequential( *[self.get_modern_deepconv(
                    inp             =   1 if layer_idx == 0 else fix_channel, 
                    oup             =   fix_channel,
                    kernel_size     =   (kernel_size,   1),
                    pooling_size    =   (pooling_size,  1) ) 
                    for layer_idx in range(conv_layers)]
                )
        # self.pe         = PositionalEmbedding(d_model=get_data_size(data_name=data_name, is_sup= True)[-1])
        self.d_model    = self.num_features = self.embedding_dim = embedding_dim = fix_channel
        final_T,final_S = GetFeatureMapSize(data_name,conv_layers,padding = True, larger_max= False , is_sup= True )

        if if_abs_pos_embed:
            self.pos_embed  = nn.Parameter(torch.zeros(1,final_T,final_S))
            self.pos_drop   = nn.Dropout(p=pos_p)

        self.if_abs_pos_embed = if_abs_pos_embed
        config = MambaConfig(d_model=16, n_layers=1,use_cuda=use_cuda)
        self.mambas     = nn.ModuleList(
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
        self.norm_f     = (nn.LayerNorm if not rms_norm else RMSNorm)(
            embedding_dim, eps=norm_epsilon
        )
        self.cls_drop   = nn.Dropout(p=cls_p)
        self.FC         = nn.Linear( final_T*final_S*embedding_dim, get_classes(data_name))

        self.apply(
            partial(
                _init_weights,
                n_layer=mamba_layers,
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )

        
    def forward(self, x, inference_params = None ):
        # b,s,t,c -> b,1,T,s*c
        x               = rearrange(x, 'b s t c -> b t (c s)').unsqueeze(1)
        # Patchifing: b,1,l,s -> b,c,l//16,s = b,c,t,s
        x               = self.Encoder(x)
        if self.if_abs_pos_embed:
            x               = x + self.pos_embed
            x               = self.pos_drop(x)
        B,C,T,S         = x.shape
        residual        = None
        # b,c,t,s -> b,t*s,c  = b,t,n
        hidden_states   = rearrange(x, 'b c t s -> b (t s) c')
        hidden_states_seq, hidden_states_flip = torch.split(hidden_states, C//2, dim=-1)
        hidden_states   = torch.cat([hidden_states_seq,hidden_states_flip.flip([1])],dim=-1)
        for i in range(len(self.mambas) // 2):

            # Spatial Modeling  
            hidden_states_s, residual_s = self.mambas[i * 2](
                hidden_states, residual
            )
            # Temporal Modeling
            hidden_states_t = rearrange(hidden_states, 'b (t s) c -> b (s t) c',t=T,s=S)
            residual_t      = None
            hidden_states_t, residual_t = self.mambas[i * 2 + 1](
                hidden_states_t, residual_t
            )

            # Fusion
            hidden_states   = hidden_states_t  + hidden_states_s 
            residual        = residual_s

        if not self.fused_add_norm: 
            residual        = (hidden_states + residual) if residual is not None else hidden_states
            hidden_states   = F.silu(self.norm_f(residual.to(dtype=self.norm_f.weight.dtype)))
        else:
            # Set prenorm=False here since we don't need the residual
            fused_add_norm_fn = self.norm_f
            hidden_states = fused_add_norm_fn(
                hidden_states,
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,  
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )

        # b,t,n - > b,n  latent vector with effective information
        out             =   self.FC(self.cls_drop(hidden_states.flatten(1)))
        return out 

    def get_modern_deepconv(self, inp, oup, kernel_size, pooling_size):
        return nn.Sequential(
            nn.Conv2d(      
                        inp, 
                        oup, 
                        kernel_size =   kernel_size, 
                        padding     =   (   kernel_size[0]//2,  kernel_size[1]//2   ),
                        # groups      =   oup if inp == oup else 1,
                        ),
            nn.BatchNorm2d( oup ),
            nn.ReLU(True),
            nn.MaxPool2d(   
                        kernel_size, 
                        pooling_size, 
                        padding     =   (   kernel_size[0]//2,  kernel_size[1]//2   )
                        )
        )

def _init_weights(
    module,
    n_layer,
    initializer_range=0.02,  # Now only used for embedding layer.
    rescale_prenorm_residual=True,
    n_residuals_per_layer=1,  # Change to 2 if we have MLP
):
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
        #   > A modified initialization which accounts for the accumulation on the residual path with model depth. Scale
        #   > the weights of residual layers at initialization by a factor of 1/√N where N is the # of residual layers.
        #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
        #
        # Reference (Megatron-LM): https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                # Special Scaled Initialization --> There are 2 Layer Norms per Transformer Block
                # Following Pytorch init, except scale by 1/sqrt(2 * n_layer)
                # We need to reinit p since this code could be called multiple times
                # Having just p *= scale would repeatedly scale it down
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)



    



