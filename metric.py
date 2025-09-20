from thop.profile import profile
from thop import clever_format 
import torch
import numpy as np
import time
from common import maxp_list,channel_list,conv_list, first_maxp_list

def normalize_dataset_name(name: str) -> str:
    """将带有后缀的数据集名称（如 opp_24_12_s25、opp_24_12_s50_fps20）映射回基础名称。
    不匹配时原样返回。
    """
    bases = [
        'opp_24_12', 'opp_60_30',
        'realworld_40_20', 'realworld_100_50',
        'realdisp_40_20', 'realdisp_100_50',
        'skoda_right_78_39', 'skoda_right_196_98'
    ]
    for base in bases:
        if name == base or name.startswith(base + '_'):
            return base
    return name

Model_Seen_SSL_F_Size = {
    # (batch_size, num_nodes, time_length, node_dim)
    'opp_24_12'           : (     1, 5, 24, 9     ) ,
    'opp_60_30'           : (     1, 5, 60, 9     ) ,
    'realworld_40_20'     : (     1, 7, 40, 9     ) ,
    'realworld_100_50'    : (     1, 7, 100, 9    ) ,
    'realdisp_40_20'      : (     1, 9, 40, 9     ) ,
    'realdisp_100_50'     : (     1, 9, 100, 9    ) ,
    'skoda_right_78_39'   : (     1, 10, 78, 3    ) ,
    'skoda_right_196_98'  : (     1, 10, 196, 3   ) ,
}
Model_Seen_Sup_F_Size = {
    'opp_24_12'           : (     1, 1, 24, 5*9     ) ,
    'opp_60_30'           : (     1, 1, 60, 5*9     ) ,
    'realworld_40_20'     : (     1, 1, 40, 9*7    ) ,
    'realworld_100_50'    : (     1, 1, 100, 9*7    ) ,
    'realdisp_40_20'      : (     1, 1, 40, 9*9    ) ,
    'realdisp_100_50'     : (     1, 1, 100, 9*9    ) ,
    'skoda_right_78_39'   : (     1, 1, 78,  10*3     ) ,
    'skoda_right_196_98'  : (     1, 1, 196,  10*3     ) ,
}

def Reture_F_SIZE(dataset , is_sup=False):
    base = normalize_dataset_name(dataset)
    # 解析 fps 后缀（如 *_fps20），未提供则使用各基准fps
    base_fps = 30 if base.startswith('opp_') else (50 if base.startswith('realdisp_') else 30)
    fps = base_fps
    if '_fps' in dataset:
        try:
            fps = int(dataset.split('_fps')[-1].split('_')[0])
        except Exception:
            fps = base_fps
    if not is_sup:
        size = list(Model_Seen_SSL_F_Size[base])
        # 按基准fps比例缩放时间维（无后缀时比值为1）
        if base in ['opp_24_12', 'opp_60_30']:
            size[2] = max(1, int(round(size[2] * (fps / 30.0))))
        if base in ['realdisp_40_20', 'realdisp_100_50']:
            size[2] = max(1, int(round(size[2] * (fps / 50.0))))
        return tuple(size)
    else:
        size = list(Model_Seen_Sup_F_Size[base])
        if base in ['opp_24_12', 'opp_60_30']:
            size[2] = max(1, int(round(size[2] * (fps / 30.0))))
        if base in ['realdisp_40_20', 'realdisp_100_50']:
            size[2] = max(1, int(round(size[2] * (fps / 50.0))))
        return tuple(size)

# def Reture_F_SIZE(dataset , is_sup=False):
#     if not is_sup:
#         original_size = Model_Seen_SSL_F_Size[dataset]
#     else:
#         original_size = Model_Seen_Sup_F_Size[dataset]
#     # 如果原始是四维，则转换为三维
#     if len(original_size) == 4:
#         batch_size, num_sensors, timesteps, features_per_sensor = original_size
#         return (batch_size, timesteps, num_sensors * features_per_sensor)
#     else:
#         return original_size
    

class Timer:
    """Record multiple running times."""
    def __init__(self):
        self.times = []
        self.start()

    def start(self):
        """Start the timer."""
        self.tik = time.time()

    def stop(self):
        """Stop the timer and record the time in a list."""
        self.times.append(time.time() - self.tik)
        return self.times[-1]

    def avg(self):
        """Return the average time."""
        return sum(self.times) / len(self.times)

    def sum(self):
        """Return the sum of time."""
        return sum(self.times)

    def cumsum(self):
        """Return the accumulated time."""
        return np.array(self.times).cumsum().tolist()

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name   = name
        self.fmt    = fmt
        self.reset()

    def reset(self):
        self.val    = 0
        self.avg    = 0
        self.sum    = 0
        self.count  = 0

    def update(self, val, n=1):
        self.val    =   val
        self.sum    +=  val * n
        self.count  +=  n
        self.avg    =   self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)

def get_data_size(data_name, is_sup = False ):
    base_name = normalize_dataset_name(data_name)
    # 解析 fps 后缀（如 *_fps20），未提供则使用各基准fps
    base_fps = 30 if base_name.startswith('opp_') else (50 if base_name.startswith('realdisp_') else 30)
    fps = base_fps
    if '_fps' in data_name:
        try:
            fps = int(data_name.split('_fps')[-1].split('_')[0])
        except Exception:
            fps = base_fps
    Model_Seen_SSL_F_Size = {
    }
    Model_Seen_Sup_F_Size = {
        'opp_24_12'           : (     1, 1, 24, 5*9     ) ,
        'opp_60_30'           : (     1, 1, 60, 5*9     ) ,
        'realworld_40_20'     : (     1, 1, 40, 9*7    ) ,
        'realworld_100_50'    : (     1, 1, 100, 9*7    ) ,
        'realdisp_40_20'      : (     1, 1, 40, 9*9    ) ,
        'realdisp_100_50'     : (     1, 1, 100, 9*9    ) ,
        'skoda_right_78_39'   : (     1, 1, 78,  10*3     ) ,
        'skoda_right_196_98'  : (     1, 1, 196,  10*3     ) ,
    }
    if is_sup:
        size_dict = Model_Seen_Sup_F_Size
    else:
        size_dict = Model_Seen_SSL_F_Size
    if base_name in size_dict:
        base_size = list(size_dict[base_name])
        # 按基准fps缩放时间维（无后缀时比值为1）
        if base_name in ['opp_24_12', 'opp_60_30']:
            base_T = base_size[2]
            new_T = int(round(base_T * (fps / 30.0)))
            base_size[2] = max(1, new_T)
        if base_name in ['realdisp_40_20', 'realdisp_100_50']:
            base_T = base_size[2]
            new_T = int(round(base_T * (fps / 50.0)))
            base_size[2] = max(1, new_T)
        size = tuple(base_size)
    else:
        print(base_name)
        raise Exception( 'please input correct data name')
    return size

def get_classes(data_name):
    data_name = normalize_dataset_name(data_name)
    if data_name in channel_list.keys():
        classes =  channel_list[data_name][-1]
    else:
        raise Exception( 'please input correct data name')
    return classes


def GetFeatureMapSizeByConv(data_name,idex_layer):
    data_name = normalize_dataset_name(data_name)
    size = get_data_size(data_name,is_sup=True)[2:]
    conv_size = conv_list[data_name]
    h,w = size
    if idex_layer > 0:
        for i in range(idex_layer):
            h   =  h - conv_size[0][0] + 1
            w   =  w - conv_size[0][1] + 1
        return ( h , w )
    else:
        raise  ValueError(f'check your idex_layer')

def GetFeatureMapSizeBySelfMax(data_name , max_size, idex_layer):
    data_name = normalize_dataset_name(data_name)
    size = get_data_size(data_name)[2:]
    h,w  = size
    if idex_layer > 0:
        for i in range(idex_layer):
            h //= max_size[0]
            w //= max_size[1]
        return ( h , w )
    else:
        raise  ValueError(f'check your idex_layer')

def GetFlopsAndParams(
        dataset,
        model,
        logger = None , 
        is_sup = False, 
        use_cuda = True ):
    # 为避免 FC 维度不一致：统一以 sup 视图的 T 作为时间长度
    base_name = normalize_dataset_name(dataset)
    if not is_sup:
        b_s_t_c = list(Reture_F_SIZE(dataset, False))
        b_1_t_s = list(Reture_F_SIZE(dataset, True))
        # b, s, t, c -> b, s, T(sup), c
        b_s_t_c[2] = b_1_t_s[2]
        x = torch.randn(*tuple(b_s_t_c))
    else:
        x = torch.randn(*Reture_F_SIZE(dataset, True))
    if use_cuda:
        x,  model = x.cuda(), model.cuda()
    else:
        x,  model = x.cpu(), model.cpu()

    total_ops, total_params = profile(model, (x,), verbose=False)
    macs, _                 = clever_format([total_ops, total_params], "%.3f")
    flops, params           = clever_format([total_ops*2, total_params], "%.3f")
    if logger:
        logger.info(f'==>MACs of model that runs the {dataset} is {macs}')
        logger.info(f'==>FLOPs of model that runs the {dataset} is {flops}')
        logger.info(f'==>Params of model that runs the {dataset} is {params}'  )
    else:
        print(f'==>MACs of model that runs the {dataset} is {macs}')
        print(f'==>FLOPs of model that runs the {dataset} is {flops}')
        print(f'==>Params of model that runs the {dataset} is {params}'  )
    return flops,params


# def GetInferredSpeed(
#         dataset,
#         model,
#         times, 
#         is_sup = False, 
#         use_cuda = True    ):
#     x       = torch.randn(*Reture_F_SIZE(dataset,is_sup))
#     if use_cuda:
#         x,  model = x.cuda(), model.cuda()
#     else:
#         x,  model = x.cpu(), model.cpu()
#     each_times = []
#     model.eval()
#     for i in range(times):
#         start_time = time.time()
#         model(x)
#         stop_time = time.time()
#         each_times.append((stop_time-start_time)*1000)
#     return np.mean(each_times)

def GetInferredSpeed(
        dataset,
        model,
        times, 
        is_sup = False, 
        use_cuda = True    ):
    x       = torch.randn(*Reture_F_SIZE(dataset,is_sup))
    print(x.shape)
    if use_cuda:
        x,  model = x.cuda(), model.cuda()
    else:
        x,  model = x.cpu(), model.cpu()
    each_times = []
    model.eval()
    for i in range(times):
        start_time = time.time()
        model(x)
        stop_time = time.time()
        each_times.append((stop_time-start_time)*1000)
    return np.mean(each_times)

def GetFeatureMapSize(data_name,idex_layer,padding=False, larger_max=False , is_sup = False ):
    original_name = data_name
    base_name = normalize_dataset_name(data_name)
    size = get_data_size(original_name, is_sup)[2:]
    maxpooling_size = maxp_list[base_name]
    first_maxp_size = first_maxp_list[base_name]
    h,w = size
    if idex_layer > 0:
        for i in range(idex_layer):
            if padding:
                if larger_max and i == 0:
                    h = (( h  - first_maxp_size[0][0] + first_maxp_size[2][0] * 2 + first_maxp_size[1][0] ) // first_maxp_size[1][0]) 
                    w = (( w  - first_maxp_size[0][1] + first_maxp_size[2][1] * 2 + first_maxp_size[1][1] ) // first_maxp_size[1][1]) 
                else:
                    h = (( h  - maxpooling_size[0][0] + maxpooling_size[2][0] * 2 + maxpooling_size[1][0] ) // maxpooling_size[1][0]) 
                    w = (( w  - maxpooling_size[0][1] + maxpooling_size[2][1] * 2 + maxpooling_size[1][1] ) // maxpooling_size[1][1]) 
            else:
                h //= maxpooling_size[0][0]
                w //= maxpooling_size[0][1]
        return ( h , w )
    elif idex_layer == 0:
        return ( h , w )
    else:
        raise  ValueError(f'check your idex_layer')


def GetFeatureMapSize1D(data_name,idex_layer, padding=False, larger_max=False , is_sup = False , odd= True):
    original_name = data_name
    base_name = normalize_dataset_name(data_name)
    size = get_data_size(original_name, is_sup)[2:]
    maxpooling_size = maxp_list[base_name]
    h,w = size
    if idex_layer > 0:
        for i in range(idex_layer):
            if odd:
                if i%2 != 0:
                    if padding:
                        h = ( h  - maxpooling_size[0][0] + maxpooling_size[2][0] * 2 + maxpooling_size[1][0] ) // maxpooling_size[1][0]
                    else:
                        h //= maxpooling_size[0][0]
                else:
                    h = h
            else:
                if padding:
                    h = ( h  - maxpooling_size[0][0] + maxpooling_size[2][0] * 2 + maxpooling_size[1][0] ) // maxpooling_size[1][0]
                else:
                    h //= maxpooling_size[0][0]
        return h,w 
    elif idex_layer == 0:
        return h,w 
    else:
        raise  ValueError(f'check your idex_layer')


def SelfGetFeatureMapSize(data_name,idex_layer,kernel_size,sub_size, padding_size,is_sup = False ):
    original_name = data_name
    size = get_data_size(original_name, is_sup)[2:]
    h,w = size
    if idex_layer > 0:
        for i in range(idex_layer):
            h = (( h  - kernel_size[0] + padding_size[0] * 2 + sub_size[0] ) // sub_size[0]) 
            w = (( w  - kernel_size[1] + padding_size[1] * 2 + sub_size[1] ) // sub_size[1]) 
        return ( h , w )
    elif idex_layer == 0:
        return ( h , w )
    else:
        raise  ValueError(f'check your idex_layer')

