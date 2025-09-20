import numpy as np
import torch
from torch.utils.data.dataset import TensorDataset
from torch.utils.data import DataLoader
from torch.autograd import Variable
from scipy.signal import resample
from sklearn.preprocessing import StandardScaler
import data

def edge_init(node_num, cuda):
    
    off_diag    = np.ones([node_num, node_num]) - np.eye(node_num) # (5, 5)
    rel_rec     = np.array(encode_onehot(np.where(off_diag)[0]), dtype=np.float32)
    rel_send    = np.array(encode_onehot(np.where(off_diag)[1]), dtype=np.float32)

    relation_num = node_num - 1
    rel_rec_undirected = np.empty([0, node_num])
    rel_send_undirected = np.empty([0, node_num])
    for k in range(1, relation_num + 1):
        rel_rec_undirected  = np.concatenate( (rel_rec_undirected,rel_rec[((k-1)*relation_num+k-1):(k*relation_num),:] ), axis=0)
        rel_send_undirected  = np.concatenate( (rel_send_undirected,rel_send[((k-1)*relation_num+k-1):(k*relation_num),:] ), axis=0)

    rel_rec_undirected = torch.FloatTensor(rel_rec_undirected)
    rel_send_undirected = torch.FloatTensor(rel_send_undirected)   

    if cuda:
        rel_rec_undirected = rel_rec_undirected.cuda()
        rel_send_undirected = rel_send_undirected.cuda()
        
    rel_rec_undirected = Variable(rel_rec_undirected)
    rel_send_undirected = Variable(rel_send_undirected)

    return rel_rec_undirected, rel_send_undirected

def load_data(name='opp_24_12', batch_size=64, test_user=0, train_percentage=1.0, model_name=None):

    if 'opp' in name:
        _dataset = data.Opportunity(name = name)
        train_x, train_y, test_x, test_y = _dataset.load_data(test_user)

        invalid_feature = np.arange(0, 36)
        train_x  = np.delete( train_x, invalid_feature, axis = 2 )
        test_x  = np.delete( test_x, invalid_feature, axis = 2 )

        train_x = train_x[:,:,:45]
        test_x = test_x[:,:,:45]

        # 检查数组是否为空，避免 reshape 错误
        if train_x.size == 0:
            raise ValueError("训练数据为空，无法进行 reshape 操作。请检查数据加载过程。")
        if test_x.size == 0:
            raise ValueError("测试数据为空，无法进行 reshape 操作。请检查数据加载过程。")

        train_x = train_x.reshape(train_x.shape[0], train_x.shape[1], -1, 9)
        test_x  = test_x.reshape(test_x.shape[0], test_x.shape[1], -1, 9)
        train_x = np.transpose(train_x, [0, 2, 1, 3])
        test_x  = np.transpose(test_x, [0, 2, 1, 3])

        # 动态WHAR模型对时间维度有固定期望（如 opp_24_12 -> T=24）。
        # 当更改fps导致T变化（如20Hz->T=16）时，这里将时间维重采样回目标长度，避免conv1d输入通道不匹配。
        if model_name in ['DynamicWHAR', 'DynamicWHAR_CBRM']:
            target_T = None
            if 'opp_24_12' in name:
                target_T = 24
            elif 'opp_60_30' in name:
                target_T = 60
            if target_T is not None and train_x.shape[2] != target_T:
                train_x = resample(train_x, target_T, axis=2)
                test_x  = resample(test_x,  target_T, axis=2)

    elif 'realdisp' in name:
        _dataset = data.Realdisp(name = name)
        train_x, train_y, test_x, test_y = _dataset.load_data(test_user)
        
        train_x = train_x.reshape(train_x.shape[0], train_x.shape[1], -1, 13)
        test_x  = test_x.reshape(test_x.shape[0], test_x.shape[1], -1, 13)
        train_x = np.transpose(train_x, [0, 2, 1, 3])
        test_x  = np.transpose(test_x, [0, 2, 1, 3])
        
        train_x = train_x[:, :, :, :9]
        test_x = test_x[:, :, :, :9]

        # realdisp 系列（40/100帧）在 DynamicWHAR 下也固定期望时间长度，若 fps 改变导致 T 变化，则重采样回目标 T
        if model_name in ['DynamicWHAR', 'DynamicWHAR_CBRM']:
            target_T = None
            if 'realdisp_40_20' in name:
                target_T = 40
            elif 'realdisp_100_50' in name:
                target_T = 100
            if target_T is not None and train_x.shape[2] != target_T:
                train_x = resample(train_x, target_T, axis=2)
                test_x  = resample(test_x,  target_T, axis=2)
        
    elif 'realworld' in name:
        _dataset = data.Realworld(name = name)
        train_x, train_y, test_x, test_y = _dataset.load_data(test_user)
        
        train_x = train_x.reshape(train_x.shape[0], train_x.shape[1], -1, 9)
        test_x  = test_x.reshape(test_x.shape[0], test_x.shape[1], -1, 9)
        train_x = np.transpose(train_x, [0, 2, 1, 3])
        test_x  = np.transpose(test_x, [0, 2, 1, 3])

    elif 'skoda' in name:
        _dataset = data.Skoda(name = name)
        train_x, train_y, val_x, val_y, test_x, test_y = _dataset.load_data(test_user)

        train_x = train_x.reshape(train_x.shape[0], train_x.shape[1], -1, 3)
        val_x   = val_x.reshape(val_x.shape[0], val_x.shape[1], -1, 3)
        test_x  = test_x.reshape(test_x.shape[0], test_x.shape[1], -1, 3)

        train_x = np.transpose(train_x, [0, 2, 1, 3])
        val_x = np.transpose(val_x, [0, 2, 1, 3])
        test_x  = np.transpose(test_x, [0, 2, 1, 3])

    # UniMTS特定的数据预处理：重采样到20Hz和标准化
    if model_name == 'UniMTS_STGCN':
        print("🔄 UniMTS模型检测到，执行20Hz重采样和标准化预处理...")
        train_x, test_x = _unimts_preprocessing(train_x, test_x, name)
    
    train_x = torch.FloatTensor(train_x)
    train_y = torch.LongTensor(train_y)
    test_x  = torch.FloatTensor(test_x)
    test_y  = torch.LongTensor(test_y)  
    print(f"处理前==>训练集数量: {len(train_x)}, 测试集数量: {len(test_x)}, 训练集比率：{train_percentage}",test_y)

    if train_percentage != 1.0:
        # 根据百分比划分训练集
        train_size      = int(len(train_x) * train_percentage)
        train_data, _   = torch.utils.data.random_split(TensorDataset(train_x, train_y), [train_size, len(train_x) - train_size])
    else:
        train_data  = TensorDataset(train_x, train_y)
    test_data   = TensorDataset(test_x, test_y)    


    train_data_loader = DataLoader(train_data, batch_size=batch_size)
    test_data_loader  = DataLoader(test_data, batch_size=batch_size)           
    print(f"处理后==>训练集数量: {len(train_data)}, 测试集数量: {len(test_data)}, 训练集比率：{train_percentage}")
    return train_data_loader, test_data_loader


def simply_load_data(name='opp_24_12', batch_size=64, test_user=0, train_percentage=1.0, model_name=None):

    if 'opp' in name:
        _dataset = data.Opportunity(name = name)
        train_x, train_y, test_x, test_y = _dataset.load_data(test_user)

        invalid_feature = np.arange(0, 36)
        train_x  = np.delete( train_x, invalid_feature, axis = 2 )
        test_x  = np.delete( test_x, invalid_feature, axis = 2 )

        train_x = train_x[:,:,:45]
        test_x = test_x[:,:,:45]

        # 检查数组是否为空，避免 reshape 错误
        if train_x.size == 0:
            raise ValueError("训练数据为空，无法进行 reshape 操作。请检查数据加载过程。")
        if test_x.size == 0:
            raise ValueError("测试数据为空，无法进行 reshape 操作。请检查数据加载过程。")

        train_x = train_x.reshape(train_x.shape[0], train_x.shape[1], -1, 9)
        test_x  = test_x.reshape(test_x.shape[0], test_x.shape[1], -1, 9)
        train_x = np.transpose(train_x, [0, 2, 1, 3])
        test_x  = np.transpose(test_x, [0, 2, 1, 3])

    elif 'realdisp' in name:
        _dataset = data.Realdisp(name = name)
        train_x, train_y, test_x, test_y = _dataset.load_data(test_user)
        
        train_x = train_x.reshape(train_x.shape[0], train_x.shape[1], -1, 13)
        test_x  = test_x.reshape(test_x.shape[0], test_x.shape[1], -1, 13)
        train_x = np.transpose(train_x, [0, 2, 1, 3])
        test_x  = np.transpose(test_x, [0, 2, 1, 3])
        
        train_x = train_x[:, :, :, :9]
        test_x = test_x[:, :, :, :9]
        
    elif 'realworld' in name:
        _dataset = data.Realworld(name = name)
        train_x, train_y, test_x, test_y = _dataset.load_data(test_user)
        
        train_x = train_x.reshape(train_x.shape[0], train_x.shape[1], -1, 9)
        test_x  = test_x.reshape(test_x.shape[0], test_x.shape[1], -1, 9)
        train_x = np.transpose(train_x, [0, 2, 1, 3])
        test_x  = np.transpose(test_x, [0, 2, 1, 3])

    elif 'skoda' in name:
        _dataset = data.Skoda(name = name)
        train_x, train_y, val_x, val_y, test_x, test_y = _dataset.load_data(test_user)

        train_x = train_x.reshape(train_x.shape[0], train_x.shape[1], -1, 3)
        val_x   = val_x.reshape(val_x.shape[0], val_x.shape[1], -1, 3)
        test_x  = test_x.reshape(test_x.shape[0], test_x.shape[1], -1, 3)

        train_x = np.transpose(train_x, [0, 2, 1, 3])
        val_x = np.transpose(val_x, [0, 2, 1, 3])
        test_x  = np.transpose(test_x, [0, 2, 1, 3])

    # UniMTS特定的数据预处理：重采样到20Hz和标准化
    if model_name == 'UniMTS_STGCN':
        print("🔄 UniMTS模型检测到，执行20Hz重采样和标准化预处理...")
        train_x, test_x = _unimts_preprocessing(train_x, test_x, name)

    return train_x,train_y,test_x,test_y  


def _unimts_preprocessing(train_x, test_x, dataset_name):
    """
    UniMTS特定的数据预处理：重采样到20Hz和标准化
    
    Args:
        train_x: 训练数据 (samples, nodes, time, features)
        test_x: 测试数据 (samples, nodes, time, features)  
        dataset_name: 数据集名称
    
    Returns:
        处理后的训练和测试数据
    """
    print(f"📊 原始数据形状 - 训练: {train_x.shape}, 测试: {test_x.shape}")
    
    # 根据数据集确定原始采样率
    if 'opp_24_12' in dataset_name:
        original_sampling_rate = 30  # Opportunity数据集原始采样率
    elif 'opp_60_30' in dataset_name:
        original_sampling_rate = 30
    elif 'realworld' in dataset_name:
        original_sampling_rate = 50  # RealWorld数据集
    elif 'realdisp' in dataset_name:
        original_sampling_rate = 50  # RealDisp数据集
    elif 'skoda' in dataset_name:
        original_sampling_rate = 98  # Skoda数据集
    else:
        print(f"⚠️ 未知数据集 {dataset_name}，使用默认采样率30Hz")
        original_sampling_rate = 30
    
    target_sampling_rate = 20  # UniMTS要求的20Hz
    
    # 如果已经是20Hz，跳过重采样
    if original_sampling_rate == target_sampling_rate:
        print("✅ 数据已经是20Hz，跳过重采样步骤")
    else:
        print(f"🔄 重采样: {original_sampling_rate}Hz → {target_sampling_rate}Hz")
        
        # 计算新的时间长度
        original_time_length = train_x.shape[2]
        new_time_length = int((original_time_length / original_sampling_rate) * target_sampling_rate)
        
        print(f"📏 时间维度变化: {original_time_length} → {new_time_length}")
        
        # 对训练数据进行重采样
        train_resampled = np.zeros((train_x.shape[0], train_x.shape[1], new_time_length, train_x.shape[3]))
        for i in range(train_x.shape[0]):
            for j in range(train_x.shape[1]):
                for k in range(train_x.shape[3]):
                    # 对每个节点的每个特征维度进行重采样
                    train_resampled[i, j, :, k] = resample(
                        train_x[i, j, :, k], 
                        new_time_length
                    )
        
        # 对测试数据进行重采样
        test_resampled = np.zeros((test_x.shape[0], test_x.shape[1], new_time_length, test_x.shape[3]))
        for i in range(test_x.shape[0]):
            for j in range(test_x.shape[1]):
                for k in range(test_x.shape[3]):
                    test_resampled[i, j, :, k] = resample(
                        test_x[i, j, :, k], 
                        new_time_length
                    )
        
        train_x = train_resampled
        test_x = test_resampled
    
    # 数据标准化（按特征维度进行标准化）
    print("📐 执行数据标准化...")
    
    # 合并训练和测试数据来计算统计量
    combined_x = np.concatenate([train_x, test_x], axis=0)
    original_shape = combined_x.shape
    
    # 重塑为 (samples*time, nodes*features) 进行标准化
    combined_x_reshaped = combined_x.reshape(-1, combined_x.shape[1] * combined_x.shape[3])
    
    # 标准化
    scaler = StandardScaler()
    combined_x_normalized = scaler.fit_transform(combined_x_reshaped)
    
    # 恢复原始形状
    combined_x_normalized = combined_x_normalized.reshape(original_shape)
    
    # 分离训练和测试数据
    train_samples = train_x.shape[0]
    train_x = combined_x_normalized[:train_samples]
    test_x = combined_x_normalized[train_samples:]
    
    print(f"✅ UniMTS预处理完成 - 训练: {train_x.shape}, 测试: {test_x.shape}")
    print(f"📊 数据统计 - 均值: {np.mean(train_x):.4f}, 标准差: {np.std(train_x):.4f}")
    
    return train_x, test_x


def encode_onehot(labels):
    classes = set(labels)
    classes_dict = {c: np.identity(len(classes))[i, :] for i, c in
                    enumerate(classes)}
    labels_onehot = np.array(list(map(classes_dict.get, labels)),
                             dtype=np.int32)
    return labels_onehot