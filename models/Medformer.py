"""
Medformer模型，适配时序分类任务
输入格式: (batch_size, num_nodes, time_length, node_dim)
输出格式: (batch_size, num_classes)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from layers import (
    Encoder, EncoderLayer, MedformerLayer, ListPatchEmbedding
)


class Medformer(nn.Module):
    """
    Medformer模型，适配时序分类任务
    基于: https://arxiv.org/pdf/2405.19363
    """

    def __init__(self,
                 node_num=None,           # 节点数量 (num_nodes)
                 node_dim=None,           # 节点维度 (node_dim)
                 window_size=None,        # 时间窗口长度 (time_length)
                 class_num=None,          # 分类类别数
                 # Medformer特有参数
                 d_model=128,             # 模型维度
                 n_heads=8,               # 注意力头数
                 e_layers=3,              # encoder层数
                 d_ff=256,                # feed forward维度
                 dropout=0.1,             # dropout率
                 patch_len_list="16,32",  # patch长度列表
                 augmentations="none",    # 数据增强
                 activation="gelu",       # 激活函数
                 output_attention=False,  # 是否输出注意力权重
                 no_inter_attn=False,     # 是否禁用inter attention
                 single_channel=False     # 是否单通道模式
                 ):
        super(Medformer, self).__init__()

        self.task_name = "classification"
        self.pred_len = 0  # 不用于预测
        self.output_attention = output_attention
        self.single_channel = single_channel

        # 输入参数
        self.node_num = node_num
        self.node_dim = node_dim
        self.window_size = window_size
        self.class_num = class_num

        # 计算enc_in: 如果single_channel=False，enc_in = node_num * node_dim
        # 如果single_channel=True，enc_in = node_num
        if single_channel:
            self.enc_in = node_num  # 每个节点作为单独的通道
        else:
            self.enc_in = node_num * node_dim  # 将所有节点和维度展平

        # Embedding
        patch_len_list = list(map(int, patch_len_list.split(",")))
        stride_list = patch_len_list
        seq_len = window_size

        # 计算patch_num_list
        patch_num_list = [
            int((seq_len - patch_len) / stride + 2)
            for patch_len, stride in zip(patch_len_list, stride_list)
        ]

        augmentations = augmentations.split(",")

        self.enc_embedding = ListPatchEmbedding(
            self.enc_in,
            d_model,
            seq_len,
            patch_len_list,
            stride_list,
            dropout,
            augmentations,
            self.single_channel,
        )

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    MedformerLayer(
                        len(patch_len_list),
                        d_model,
                        n_heads,
                        dropout,
                        output_attention,
                        no_inter_attn,
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model),
        )

        # Classification head
        self.act = F.gelu
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(
            d_model * len(patch_num_list),
            class_num,
        )

        # 初始化权重
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, x):
        """
        输入: x (batch_size, num_nodes, time_length, node_dim)
        输出: (batch_size, num_classes)
        """
        batch_size, num_nodes, time_length, node_dim = x.shape

        if self.single_channel:
            # single_channel模式: (batch_size, num_nodes, time_length, node_dim)
            # 需要重塑为 (batch_size * num_nodes, time_length, node_dim)
            x = x.view(batch_size * num_nodes, time_length, node_dim)
        else:
            # normal模式: 展平所有节点和维度
            # (batch_size, num_nodes, time_length, node_dim) -> (batch_size, time_length, num_nodes * node_dim)
            x = x.view(batch_size, time_length, num_nodes * node_dim)

        # Embedding
        enc_out = self.enc_embedding(x)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        if self.single_channel:
            # single_channel模式需要额外处理
            enc_out = torch.reshape(enc_out, (batch_size, num_nodes, *enc_out.shape[-2:]))
            # 平均池化所有节点
            enc_out = torch.mean(enc_out, dim=1)

        # Output
        output = self.act(enc_out)  # (batch_size, seq_length * d_model)
        output = self.dropout(output)
        output = output.reshape(
            output.shape[0], -1
        )  # (batch_size, seq_length * d_model)
        output = self.projection(output)  # (batch_size, num_classes)
        return output



