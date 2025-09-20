# 适配输入格式: (batch_size, num_nodes, time_length, node_dim)
# 输出格式: (batch_size, num_classes)

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from collections import OrderedDict


class Feature_extractor_1DCNN_HAR(nn.Module):
    """1D CNN特征提取器，适用于HAR任务"""
    def __init__(self, input_channels, num_hidden, embedding_dimension, kernel_size=3, stride=1, dropout=0):
        super(Feature_extractor_1DCNN_HAR, self).__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(input_channels, num_hidden, kernel_size=kernel_size,
                      stride=stride, bias=False, padding=(kernel_size//2)),
            nn.BatchNorm1d(num_hidden),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
            nn.Dropout(dropout)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(num_hidden, num_hidden*2, kernel_size=kernel_size, stride=1, bias=False, padding=2),
            nn.BatchNorm1d(num_hidden*2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv1d(num_hidden*2, embedding_dimension, kernel_size=kernel_size, stride=1, bias=False, padding=3),
            nn.BatchNorm1d(embedding_dimension),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )

    def forward(self, x_in):
        # 输入维度: (batch_size * time_length * num_nodes, node_dim, 1)
        x = x_in.transpose(-1, -2)  # 转换为 (batch_size * time_length * num_nodes, 1, node_dim)
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        return x


class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(100.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        if x.is_cuda and not self.pe.is_cuda:
            self.pe = self.pe.cuda()
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class Dot_Graph_Construction_weights(nn.Module):
    """带权重的点积图构建"""
    def __init__(self, input_dim):
        super().__init__()
        self.mapping = nn.Linear(input_dim, input_dim)

    def forward(self, node_features):
        node_features = self.mapping(node_features)
        bs, N, dimen = node_features.size()

        node_features_1 = node_features.transpose(1, 2)
        Adj = torch.bmm(node_features, node_features_1)

        eyes_like = torch.eye(N).repeat(bs, 1, 1)
        if node_features.is_cuda:
            eyes_like = eyes_like.cuda()
        eyes_like_inf = eyes_like * 1e8
        Adj = F.leaky_relu(Adj - eyes_like_inf)
        Adj = F.softmax(Adj, dim=-1)
        Adj = Adj + eyes_like

        return Adj


class MPNN_mk_v2(nn.Module):
    """消息传递神经网络v2"""
    def __init__(self, input_dimension, output_dimension, k):
        super(MPNN_mk_v2, self).__init__()
        self.way_multi_field = 'sum'
        self.k = k
        theta = []
        for kk in range(self.k):
            theta.append(nn.Linear(input_dimension, output_dimension))
        self.theta = nn.ModuleList(theta)
        self.bn1 = nn.BatchNorm1d(output_dimension)

    def forward(self, X, A):
        GCN_output_ = []
        for kk in range(self.k):
            if kk == 0:
                A_ = A
            else:
                A_ = torch.bmm(A_, A)
            out_k = self.theta[kk](torch.bmm(A_, X))
            GCN_output_.append(out_k)

        if self.way_multi_field == 'cat':
            GCN_output_ = torch.cat(GCN_output_, -1)
        elif self.way_multi_field == 'sum':
            GCN_output_ = sum(GCN_output_)

        GCN_output_ = GCN_output_.transpose(-1, -2)
        GCN_output_ = self.bn1(GCN_output_)
        GCN_output_ = GCN_output_.transpose(-1, -2)

        return F.leaky_relu(GCN_output_)


def Mask_Matrix(num_node, time_length, decay_rate):
    """掩码矩阵"""
    Adj = torch.ones(num_node * time_length, num_node * time_length)
    for i in range(time_length):
        v = 0
        for r_i in range(i, time_length):
            idx_s_row = i * num_node
            idx_e_row = (i + 1) * num_node
            idx_s_col = (r_i) * num_node
            idx_e_col = (r_i + 1) * num_node
            Adj[idx_s_row:idx_e_row, idx_s_col:idx_e_col] = Adj[idx_s_row:idx_e_row, idx_s_col:idx_e_col] * (decay_rate ** v)
            v = v + 1
        v = 0
        for r_i in range(i + 1):
            idx_s_row = i * num_node
            idx_e_row = (i + 1) * num_node
            idx_s_col = (i - r_i) * num_node
            idx_e_col = (i - r_i + 1) * num_node
            Adj[idx_s_row:idx_e_row, idx_s_col:idx_e_col] = Adj[idx_s_row:idx_e_row, idx_s_col:idx_e_col] * (decay_rate ** v)
            v = v + 1

    return Adj


def Conv_GraphST(input, time_window_size, stride):
    """图时空卷积"""
    bs, time_length, num_sensors, feature_dim = input.size()
    x_ = input.transpose(1, 3)

    y_ = F.unfold(x_, (num_sensors, time_window_size), stride=stride)

    y_ = y_.view(bs, feature_dim, num_sensors, time_window_size, -1)
    y_ = y_.transpose(1, -1)

    return y_


class GraphConvpoolMPNN_block_v6(nn.Module):
    """图卷积池化MPNN块v6"""
    def __init__(self, input_dim, output_dim, num_sensors, time_length, time_window_size, stride, decay, pool_choice):
        super(GraphConvpoolMPNN_block_v6, self).__init__()
        self.time_window_size = time_window_size
        self.stride = stride
        self.output_dim = output_dim

        self.graph_construction = Dot_Graph_Construction_weights(input_dim)
        self.BN = nn.BatchNorm1d(input_dim)

        self.MPNN = MPNN_mk_v2(input_dim, output_dim, k=1)

        self.pre_relation = Mask_Matrix(num_sensors, time_window_size, decay)

        self.pool_choice = pool_choice

    def forward(self, input):
        input_con = Conv_GraphST(input, self.time_window_size, self.stride)
        bs, num_windows, num_sensors, time_window_size, feature_dim = input_con.size()
        input_con_ = input_con.transpose(2, 3)
        input_con_ = input_con_.reshape(bs*num_windows, time_window_size*num_sensors, feature_dim)

        A_input = self.graph_construction(input_con_)
        if input.is_cuda:
            self.pre_relation = self.pre_relation.cuda()
        A_input = A_input * self.pre_relation

        input_con_ = input_con_.transpose(-1, -2)
        input_con_ = self.BN(input_con_)
        input_con_ = input_con_.transpose(-1, -2)
        X_output = self.MPNN(input_con_, A_input)

        X_output = X_output.view(bs, num_windows, time_window_size, num_sensors, self.output_dim)

        if self.pool_choice == 'mean':
            X_output = torch.mean(X_output, 2)
        elif self.pool_choice == 'max':
            X_output, ind = torch.max(X_output, 2)
        else:
            print('input choice for pooling cannot be read')

        return X_output


class FC_STGNN(nn.Module):
    """FC_STGNN模型，适配多种数据集"""
    def __init__(self, data_name=None, node_num=5, node_dim=9, class_num=17, window_size=24):
        super(FC_STGNN, self).__init__()

        # 根据数据集设置参数
        if data_name is not None and ("opp_24_12" in data_name or "opp_60_30" in data_name):
            self.num_node = 5
            self.node_dim = 9
            self.class_num = 17
            self.time_length = 24 if "24_12" in data_name else 60
            self.Conv_out = 7  # 根据原始代码设置
        elif data_name is not None and "realworld" in data_name:
            self.num_node = 7
            self.node_dim = 9
            self.class_num = 8
            self.time_length = 40 if "40_20" in data_name else 100
            self.Conv_out = 10  # HAR数据集使用10
        elif data_name is not None and "realdisp" in data_name:
            self.num_node = 9
            self.node_dim = 9
            self.class_num = 33
            self.time_length = 40 if "40_20" in data_name else 100
            self.Conv_out = 12  # ISRUC数据集使用12
        elif data_name is not None and "skoda" in data_name:
            self.num_node = 10
            self.node_dim = 3
            self.class_num = 10
            self.time_length = 78 if "78_39" in data_name else 196
            self.Conv_out = 7  # RUL数据集使用7
        else:
            # 使用传入的参数或默认值
            self.num_node = node_num
            self.node_dim = node_dim
            self.class_num = class_num
            self.time_length = window_size
            self.Conv_out = 32  # 默认值
        self.lstmhidden_dim = 64
        self.lstmout_dim = 128
        self.conv_kernel = 3
        self.hidden_dim = 128
        self.num_windows = 2
        self.moving_window = [8, 16]  # 滑动窗口大小
        self.stride = [4, 8]  # 步长
        self.decay = 0.8  # 衰减率
        self.pooling_choice = 'mean'

        # 特征提取器
        self.nonlin_map = Feature_extractor_1DCNN_HAR(1, self.lstmhidden_dim, self.lstmout_dim,
                                                     kernel_size=self.conv_kernel)

        # 计算特征提取器的输出维度
        with torch.no_grad():
            dummy_input = torch.randn(self.node_dim, 1)
            dummy_output = self.nonlin_map(dummy_input.unsqueeze(0))
            feature_dim = dummy_output.numel() // dummy_output.size(0)

        self.nonlin_map2 = nn.Sequential(
            nn.Linear(feature_dim, 2 * self.hidden_dim),
            nn.BatchNorm1d(2 * self.hidden_dim)
        )

        # 位置编码
        self.positional_encoding = PositionalEncoding(2 * self.hidden_dim, 0.1, max_len=5000)

        # MPNN块
        self.MPNN1 = GraphConvpoolMPNN_block_v6(2 * self.hidden_dim, self.hidden_dim, self.num_node,
                                               self.time_length, time_window_size=self.moving_window[0],
                                               stride=self.stride[0], decay=self.decay,
                                               pool_choice=self.pooling_choice)

        self.MPNN2 = GraphConvpoolMPNN_block_v6(2 * self.hidden_dim, self.hidden_dim, self.num_node,
                                               self.time_length, time_window_size=self.moving_window[1],
                                               stride=self.stride[1], decay=self.decay,
                                               pool_choice=self.pooling_choice)

        # 动态计算分类器的输入维度
        with torch.no_grad():
            dummy_input = torch.randn(1, self.num_node, self.time_length, self.node_dim)
            dummy_output = self._forward_features(dummy_input)
            fc_input_dim = dummy_output.size(-1)

        # 分类器
        self.fc = nn.Sequential(OrderedDict([
            ('fc1', nn.Linear(fc_input_dim, 2 * self.hidden_dim)),
            ('relu1', nn.ReLU(inplace=True)),
            ('fc2', nn.Linear(2 * self.hidden_dim, 2 * self.hidden_dim)),
            ('relu2', nn.ReLU(inplace=True)),
            ('fc3', nn.Linear(2 * self.hidden_dim, self.hidden_dim)),
            ('relu3', nn.ReLU(inplace=True)),
            ('fc4', nn.Linear(self.hidden_dim, self.class_num)),
        ]))

    def _forward_features(self, X):
        """
        前向传播特征提取部分，用于计算输出维度
        """
        # 调整输入维度顺序为 (batch_size, time_length, num_nodes, node_dim)
        X = X.transpose(1, 2)  # (bs, time_length, num_nodes, node_dim)

        bs, tlen, num_node, dimension = X.size()

        # 图生成
        A_input = X.reshape(bs * tlen * num_node, dimension, 1)
        A_input_ = self.nonlin_map(A_input)
        A_input_ = A_input_.reshape(bs * tlen * num_node, -1)
        A_input_ = self.nonlin_map2(A_input_)
        A_input_ = A_input_.reshape(bs, tlen, num_node, -1)

        # 位置编码
        X_ = A_input_.reshape(bs, tlen, num_node, -1)
        X_ = X_.transpose(1, 2)
        X_ = X_.reshape(bs * num_node, tlen, -1)
        X_ = self.positional_encoding(X_)
        X_ = X_.reshape(bs, num_node, tlen, -1)
        X_ = X_.transpose(1, 2)
        A_input_ = X_

        # MPNN处理
        MPNN_output1 = self.MPNN1(A_input_)
        MPNN_output2 = self.MPNN2(A_input_)

        features1 = MPNN_output1.reshape(bs, -1)
        features2 = MPNN_output2.reshape(bs, -1)

        features = torch.cat([features1, features2], -1)
        return features

    def forward(self, X):
        """
        输入: (batch_size, num_nodes, time_length, node_dim)
        输出: (batch_size, num_classes)
        """
        # 调整输入维度顺序为 (batch_size, time_length, num_nodes, node_dim)
        X = X.transpose(1, 2)  # (bs, time_length, num_nodes, node_dim)

        bs, tlen, num_node, dimension = X.size()

        # 图生成
        A_input = X.reshape(bs * tlen * num_node, dimension, 1)
        A_input_ = self.nonlin_map(A_input)
        A_input_ = A_input_.reshape(bs * tlen * num_node, -1)
        A_input_ = self.nonlin_map2(A_input_)
        A_input_ = A_input_.reshape(bs, tlen, num_node, -1)

        # 位置编码
        X_ = A_input_.reshape(bs, tlen, num_node, -1)
        X_ = X_.transpose(1, 2)
        X_ = X_.reshape(bs * num_node, tlen, -1)
        X_ = self.positional_encoding(X_)
        X_ = X_.reshape(bs, num_node, tlen, -1)
        X_ = X_.transpose(1, 2)
        A_input_ = X_

        # MPNN处理
        MPNN_output1 = self.MPNN1(A_input_)
        MPNN_output2 = self.MPNN2(A_input_)

        features1 = MPNN_output1.reshape(bs, -1)
        features2 = MPNN_output2.reshape(bs, -1)

        features = torch.cat([features1, features2], -1)

        # 分类
        features = self.fc(features)
        return features
