# 适配输入格式: (batch_size, num_nodes, time_length, node_dim)
# 输出格式: (batch_size, num_classes)


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class Graph():
    """ The Graph to model the skeletons

    Args:
        num_node (int): Number of nodes in the graph
        strategy (string): must be one of the follow candidates
        - uniform: Uniform Labeling
        - distance: Distance Partitioning
        - spatial: Spatial Configuration
        max_hop (int): the maximal distance between two connected nodes
        dilation (int): controls the spacing between the kernel points

    """
    def __init__(self,
                 num_node=None,
                 strategy='spatial',
                 max_hop=1,
                 dilation=1):
        self.max_hop = max_hop
        self.dilation = dilation

    
        if num_node is None:
            num_node = 22

        self.num_node = num_node
        self.get_edge()
        self.hop_dis = get_hop_distance(self.num_node,
                                        self.edge,
                                        max_hop=max_hop)
        self.get_adjacency(strategy)

    def __str__(self):
        return self.A

    def get_edge(self):
        # edge is a list of [child, parent] pairs

        self_link = [(i, i) for i in range(self.num_node)]

        if self.num_node == 22:
            # 人体姿态图（原始UniMTS设计）
            neighbor_link = [(1,0), (2,1), (3,2), (4,3), (5,0), (6,5), (7,6), (8,7), (9,0), (10,9), (11,10), (12,11), \
                            (13,12), (14,11), (15,14), (16,15), (17,16), (18,11), (19,18), (20,19), (21,20)]
            self.center = 0
        else:
            neighbor_link = []
            for i in range(self.num_node):
                for j in range(self.num_node):
                    if i != j:  # 避免重复添加自连接
                        neighbor_link.append((i, j))
            self.center = 0

        self.edge = self_link + neighbor_link

    def get_adjacency(self, strategy):
        valid_hop = range(0, self.max_hop + 1, self.dilation)
        adjacency = np.zeros((self.num_node, self.num_node))
        for hop in valid_hop:
            adjacency[self.hop_dis == hop] = 1
        normalize_adjacency = normalize_digraph(adjacency)

        if strategy == 'uniform':
            A = np.zeros((1, self.num_node, self.num_node))
            A[0] = normalize_adjacency
            self.A = A
        elif strategy == 'distance':
            A = np.zeros((len(valid_hop), self.num_node, self.num_node))
            for i, hop in enumerate(valid_hop):
                A[i][self.hop_dis == hop] = normalize_adjacency[self.hop_dis ==
                                                                hop]
            self.A = A
        elif strategy == 'spatial':
            A = []
            for hop in valid_hop:
                a_root = np.zeros((self.num_node, self.num_node))
                a_close = np.zeros((self.num_node, self.num_node))
                a_further = np.zeros((self.num_node, self.num_node))
                for i in range(self.num_node):
                    for j in range(self.num_node):
                        if self.hop_dis[j, i] == hop:
                            if self.hop_dis[j, self.center] == self.hop_dis[
                                    i, self.center]:
                                a_root[j, i] = normalize_adjacency[j, i]
                            elif self.hop_dis[j, self.center] > self.hop_dis[
                                    i, self.center]:
                                a_close[j, i] = normalize_adjacency[j, i]
                            else:
                                a_further[j, i] = normalize_adjacency[j, i]
                if hop == 0:
                    A.append(a_root)
                else:
                    A.append(a_root + a_close)
                    A.append(a_further)
            A = np.stack(A)
            self.A = A
        else:
            raise ValueError("Do Not Exist This Strategy")

def get_hop_distance(num_node, edge, max_hop=1):
    A = np.zeros((num_node, num_node))
    for i, j in edge:
        A[j, i] = 1
        A[i, j] = 1

    # compute hop steps
    hop_dis = np.zeros((num_node, num_node)) + np.inf
    transfer_mat = [np.linalg.matrix_power(A, d) for d in range(max_hop + 1)]
    arrive_mat = (np.stack(transfer_mat) > 0)
    for d in range(max_hop, -1, -1):
        hop_dis[arrive_mat[d]] = d
    return hop_dis

def normalize_digraph(A):
    Dl = np.sum(A, 0)
    num_node = A.shape[0]
    Dn = np.zeros((num_node, num_node))
    for i in range(num_node):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i]**(-1)
    AD = np.dot(A, Dn)
    return AD

def normalize_undigraph(A):
    Dl = np.sum(A, 0)
    num_node = A.shape[0]
    Dn = np.zeros((num_node, num_node))
    for i in range(num_node):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i]**(-0.5)
    DAD = np.dot(np.dot(Dn, A), Dn)
    return DAD

def zero(x):
    return 0

def iden(x):
    return x

class ConvTemporalGraphical(nn.Module):
    r"""The basic module for applying a graph convolution.

    Args:
        in_channels (int): Number of channels in the input sequence data
        out_channels (int): Number of channels produced by the convolution
        kernel_size (int): Size of the graph convolving kernel
        t_kernel_size (int): Size of the temporal convolving kernel
        t_stride (int, optional): Stride of the temporal convolution. Default: 1
        t_padding (int, optional): Temporal zero-padding added to both sides of
            the input. Default: 0
        t_dilation (int, optional): Spacing between temporal kernel elements.
            Default: 1
        bias (bool, optional): If ``True``, adds a learnable bias to the output.
            Default: ``True``

    Shape:
        - Input[0]: Input graph sequence in :math:`(N, in_channels, T_{in}, V)` format
        - Input[1]: Input graph adjacency matrix in :math:`(K, V, V)` format
        - Output[0]: Output graph sequence in :math:`(N, out_channels, T_{out}, V)` format
        - Output[1]: Graph adjacency matrix for output data in :math:`(K, V, V)` format

        where
            :math:`N` is a batch size,
            :math:`K` is the spatial kernel size, as :math:`K == kernel_size[1]`,
            :math:`T_{in}/T_{out}` is a length of input/output sequence,
            :math:`V` is the number of graph nodes.
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 t_kernel_size=1,
                 t_stride=1,
                 t_padding=0,
                 t_dilation=1,
                 bias=True):
        super().__init__()

        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(in_channels,
                              out_channels * kernel_size,
                              kernel_size=(t_kernel_size, 1),
                              padding=(t_padding, 0),
                              stride=(t_stride, 1),
                              dilation=(t_dilation, 1),
                              bias=bias)

    def forward(self, x, A):
        assert A.size(0) == self.kernel_size

        x = self.conv(x)

        n, kc, t, v = x.size()
        x = x.reshape(n, self.kernel_size, kc // self.kernel_size, t, v)
        x = torch.einsum('nkctv,kvw->nctw', (x, A))

        return x.contiguous(), A

class st_gcn_block(nn.Module):
    r"""Applies a spatial temporal graph convolution over an input graph sequence.

    Args:
        in_channels (int): Number of channels in the input sequence data
        out_channels (int): Number of channels produced by the convolution
        kernel_size (tuple): Size of the temporal convolving kernel and graph convolving kernel
        stride (int, optional): Stride of the temporal convolution. Default: 1
        dropout (int, optional): Dropout rate of the final output. Default: 0
        residual (bool, optional): If ``True``, applies a residual mechanism. Default: ``True``

    Shape:
        - Input[0]: Input graph sequence in :math:`(N, in_channels, T_{in}, V)` format
        - Input[1]: Input graph adjacency matrix in :math:`(K, V, V)` format
        - Output[0]: Outpu graph sequence in :math:`(N, out_channels, T_{out}, V)` format
        - Output[1]: Graph adjacency matrix for output data in :math:`(K, V, V)` format

        where
            :math:`N` is a batch size,
            :math:`K` is the spatial kernel size, as :math:`K == kernel_size[1]`,
            :math:`T_{in}/T_{out}` is a length of input/output sequence,
            :math:`V` is the number of graph nodes.

    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 dropout=0,
                 residual=True):
        super().__init__()

        assert len(kernel_size) == 2
        assert kernel_size[0] % 2 == 1
        padding = ((kernel_size[0] - 1) // 2, 0)

        self.gcn = ConvTemporalGraphical(in_channels, out_channels,
                                         kernel_size[1])

        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                (kernel_size[0], 1),
                (stride, 1),
                padding,
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )

        if not residual:
            self.residual = zero

        elif (in_channels == out_channels) and (stride == 1):
            self.residual = iden

        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels,
                          out_channels,
                          kernel_size=1,
                          stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, A):

        res = self.residual(x)
        x, A = self.gcn(x, A)
        x = self.tcn(x) + res

        return self.relu(x), A

class UniMTS_STGCN(nn.Module):
    r"""时空图卷积网络

    Args:
        in_channels (int): Number of channels in the input data
        num_class (int): Number of classes for the classification task
        graph_cfg (dict): The arguments for building the graph
        edge_importance_weighting (bool): If ``True``, adds a learnable
            importance weighting to the edges of the graph
        **kwargs (optional): Other parameters for graph convolution units

    Shape:
        - Input: :math:`(N, V, T, C)` where
            :math:`N` is a batch size,
            :math:`V` is the number of graph nodes,
            :math:`T` is a length of input sequence,
            :math:`C` is the number of input channels.
        - Output: :math:`(N, num_class)`
    """
    def __init__(self,
                 node_num=22,
                 node_dim=3,
                 window_size=100,
                 class_num=17,
                 edge_importance_weighting=True,
                 data_bn=True,
                 **kwargs):
        super().__init__()

        self.node_num = node_num
        self.node_dim = node_dim
        self.window_size = window_size
        self.class_num = class_num
        
        # load graph
        self.graph = Graph(num_node=node_num)
        A = torch.tensor(self.graph.A,
                         dtype=torch.float32,
                         requires_grad=False)
        self.register_buffer('A', A)

        # build networks - 
        spatial_kernel_size = A.size(0)
        
        # 针对OPPO数据集优化时间卷积核大小和dropout率
        if window_size <= 30:  # opp_24_12
            temporal_kernel_size = 5  # 更小的时间卷积核，适应短序列
            # 增加dropout率防止过拟合
            dropout_rate = 0.1
        elif window_size <= 70:  # opp_60_30
            temporal_kernel_size = 5  # 中等时间卷积核
            dropout_rate = 0.1
        else:  # 其他数据集保持原配置
            temporal_kernel_size = 9
            dropout_rate = 0.1
        
        # 添加调试信息
        print(f"UniMTS_STGCN配置 - 窗口大小: {window_size}, 节点数: {node_num}, 节点维度: {node_dim}")
        print(f"优化超参数 - 时间卷积核: {temporal_kernel_size}, Dropout率: {dropout_rate}")
        
        kernel_size = (temporal_kernel_size, spatial_kernel_size)
        self.data_bn = nn.BatchNorm1d(node_dim * node_num) if data_bn else iden
        kwargs0 = {k: v for k, v in kwargs.items() if k != 'dropout'}
        
        # 保持原始网络结构，只优化超参数
        self.st_gcn_networks = nn.ModuleList((
            st_gcn_block(node_dim, 64, kernel_size, 1, residual=False, dropout=dropout_rate, **kwargs0),
            st_gcn_block(64, 64, kernel_size, 1, dropout=dropout_rate, **kwargs),
            st_gcn_block(64, 64, kernel_size, 1, dropout=dropout_rate, **kwargs),
            st_gcn_block(64, 64, kernel_size, 1, dropout=dropout_rate, **kwargs),
            st_gcn_block(64, 128, kernel_size, 2, dropout=dropout_rate, **kwargs),
            st_gcn_block(128, 128, kernel_size, 1, dropout=dropout_rate, **kwargs),
            st_gcn_block(128, 128, kernel_size, 1, dropout=dropout_rate, **kwargs),
            st_gcn_block(128, 256, kernel_size, 2, dropout=dropout_rate, **kwargs),
            st_gcn_block(256, 256, kernel_size, 1, dropout=dropout_rate, **kwargs),
            st_gcn_block(256, 512, kernel_size, 1, dropout=dropout_rate, **kwargs),
        ))
        
        self.final_channels = 512

        # initialize parameters for edge importance weighting
        if edge_importance_weighting:
            self.edge_importance = nn.ParameterList([
                nn.Parameter(torch.ones(self.A.size()))
                for i in self.st_gcn_networks
            ])
        else:
            self.edge_importance = [1] * len(self.st_gcn_networks)

        # classification head - 保持原始结构，只优化超参数
        self.fcn = nn.Conv2d(self.final_channels, class_num, kernel_size=1)

    def forward(self, x):
        """
        输入: (batch_size, num_nodes, time_length, node_dim)
        输出: (batch_size, num_classes)
        """
        # 转换输入格式: (N, V, T, C) -> (N, C, T, V)
        N, V, T, C = x.size()
        x = x.permute(0, 3, 2, 1)  # (N, C, T, V)

        # data normalization
        x = x.reshape(N, C * V, T)
        x = self.data_bn(x)
        x = x.reshape(N, C, T, V)

        # forward through ST-GCN blocks
        for gcn, importance in zip(self.st_gcn_networks, self.edge_importance):
            x, _ = gcn(x, self.A * importance)

        # global pooling
        x = F.avg_pool2d(x, x.size()[2:])  # (N, 512, 1, 1)
        x = x.reshape(N, -1, 1, 1)  # (N, 512, 1, 1)

        # classification
        x = self.fcn(x)  # (N, num_classes, 1, 1)
        x = x.reshape(N, self.class_num)  # (N, num_classes)

        return x

def UniMTS_STGCN_Simplified(node_num=22, node_dim=3, window_size=100, class_num=17):
    """简化的构造函数，方便在 main.py 中调用"""
    return UniMTS_STGCN(
        node_num=node_num,
        node_dim=node_dim,
        window_size=window_size,
        class_num=class_num,
        edge_importance_weighting=True,
        data_bn=True
    )

def load_unimts_pretrained_weights(model, pretrained_path, strict=False, verbose=True):
    """
    Args:
        model: 目标模型实例
        pretrained_path: 预训练权重路径
        strict: 是否严格匹配所有权重键
        verbose: 是否打印详细信息
    
    Returns:
        dict: 加载结果统计信息
    """
    import torch
    import os
    
    if not os.path.exists(pretrained_path):
        raise FileNotFoundError(f"预训练权重文件不存在: {pretrained_path}")
    
    if verbose:
        print(f"正在加载UniMTS预训练权重: {pretrained_path}")
    
    # 加载预训练权重
    checkpoint = torch.load(pretrained_path, map_location='cpu')
    
    # 提取ST-GCN相关的权重（以'acc.'开头的权重）
    stgcn_state_dict = {}
    for key, value in checkpoint.items():
        if key.startswith('acc.'):
            # 移除'acc.'前缀，使其匹配我们的模型结构
            new_key = key[4:]  # 去掉'acc.'
            stgcn_state_dict[new_key] = value
    
    if verbose:
        print(f"从预训练权重中提取了 {len(stgcn_state_dict)} 个ST-GCN相关参数")
    
    # 获取当前模型的state_dict
    model_state_dict = model.state_dict()
    
    # 智能匹配和加载权重
    loaded_keys = []
    skipped_keys = []
    shape_mismatch_keys = []
    
    for key, pretrained_weight in stgcn_state_dict.items():
        if key in model_state_dict:
            model_weight = model_state_dict[key]
            
            # 检查形状是否匹配
            if pretrained_weight.shape == model_weight.shape:
                model_state_dict[key] = pretrained_weight
                loaded_keys.append(key)
            else:
                shape_mismatch_keys.append((key, pretrained_weight.shape, model_weight.shape))
                if verbose:
                    print(f"⚠️ 形状不匹配，跳过 {key}: 预训练{pretrained_weight.shape} vs 当前{model_weight.shape}")
        else:
            skipped_keys.append(key)
    
    # 加载匹配的权重到模型
    model.load_state_dict(model_state_dict, strict=False)
    
    # 统计信息
    stats = {
        'total_pretrained': len(stgcn_state_dict),
        'loaded': len(loaded_keys),
        'skipped_missing': len(skipped_keys),
        'skipped_shape_mismatch': len(shape_mismatch_keys),
        'loaded_keys': loaded_keys,
        'skipped_keys': skipped_keys,
        'shape_mismatch_keys': shape_mismatch_keys
    }
    
    if verbose:
        print(f"\n📊 权重加载统计:")
        print(f"✅ 成功加载: {stats['loaded']}/{stats['total_pretrained']} 个参数")
        print(f"⚠️ 键不存在跳过: {stats['skipped_missing']} 个")
        print(f"⚠️ 形状不匹配跳过: {stats['skipped_shape_mismatch']} 个")
        
        if stats['loaded'] > 0:
            print(f"\n✅ 成功加载的权重层:")
            for key in loaded_keys:
                print(f"  - {key}")
        
        if len(shape_mismatch_keys) > 0:
            print(f"\n⚠️ 形状不匹配的权重层:")
            for key, pretrained_shape, model_shape in shape_mismatch_keys:
                print(f"  - {key}: {pretrained_shape} → {model_shape}")
    
    return stats

# 支持预训练权重的构造函数
def UniMTS_STGCN_Pretrained(node_num=22, node_dim=3, window_size=100, class_num=17, pretrained_path=None):
    """支持预训练权重的构造函数

    Args:
        node_num: 节点数量
        node_dim: 节点维度  
        window_size: 时间窗口大小
        class_num: 分类数量
        pretrained_path: 预训练权重路径
            - None: 不加载预训练权重
            - "auto": 自动从Hugging Face下载
            - 具体路径: 使用指定路径的权重文件
    """
    model = UniMTS_STGCN(
        node_num=node_num,
        node_dim=node_dim,
        window_size=window_size,
        class_num=class_num,
        edge_importance_weighting=True,
        data_bn=True
    )

    if pretrained_path is not None:
        print("🚀 UniMTS预训练权重加载")
        print("="*60)
        print("UniMTS预训练权重配置：")
        print("- 节点数: 22 (人体姿态关节)")
        print("- 特征维度: 3 (加速度xyz)")
        print("- 图结构: 人体骨架拓扑")
        print()
        print("当前模型配置：")
        print(f"- 节点数: {node_num}")
        print(f"- 特征维度: {node_dim}")
        print()
        
        try:
            if pretrained_path == "auto":
                # 自动从Hugging Face下载
                from huggingface_hub import hf_hub_download
                import os

                repo_id = "xiyuanz/UniMTS"
                checkpoint_file = "checkpoint/UniMTS.pth"

                if not os.path.exists("checkpoint"):
                    os.makedirs("checkpoint", exist_ok=True)
                
                if not os.path.exists(checkpoint_file):
                    print("正在从Hugging Face下载UniMTS预训练权重...")
                    hf_hub_download(repo_id=repo_id, filename=checkpoint_file, local_dir="./")
                    print("✅ 下载完成！")

                checkpoint_path = checkpoint_file
            else:
                checkpoint_path = pretrained_path

            # 智能加载权重
            stats = load_unimts_pretrained_weights(model, checkpoint_path, verbose=True)
            
            print("\n🎯 权重加载策略说明:")
            if stats['loaded'] > 0:
                print("✅ 部分权重加载成功！这些预训练特征将有助于模型性能")
                print("✅ 建议使用较小的学习率进行微调")
            else:
                print("⚠️ 没有匹配的权重被加载，模型将使用随机初始化")
                print("💡 这通常发生在节点数或特征维度不匹配时")
            
            print("="*60)

        except Exception as e:
            print(f"❌ 权重加载失败: {e}")
            print("🔄 模型将继续使用随机初始化权重")
            print("="*60)

    return model
