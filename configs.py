import torch 
import argparse

parser = argparse.ArgumentParser()

parser.add_argument('--model', type=str, default='DynamicWHAR_ED',
                    help='Model name.')
parser.add_argument('--dataset', type=str, default='skoda_right_196_98',
                    help='Dataset name, e.g. opp_24_12, realworld_40_20, skoda_right_78_39, realdisp_100_50.')
parser.add_argument('--Scheduling_lambda', type=float, default=0.995,
                    help='Scheduling lambda.')
parser.add_argument('--test_user', type=int, default=0, 
                    help='ID of test user.')
parser.add_argument('--seed', type=int, default=0, help='Random seed.')
parser.add_argument('--modeling_type', type=str, default='ST', help='Random seed.')
parser.add_argument('--gpu', type=int, default=0, help='gpu number.')
parser.add_argument('--smoothing', type=float, default=0.1, help='label smoothing')
parser.add_argument('--times', type=int, default=1, help='run numbers.')
parser.add_argument('--weight_decay', type=float, default=0, help='weight_decay')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='Disables CUDA training.')
parser.add_argument('--model_path', type=str, default='save', help='path to save model')

# TimeMIL 超参数
parser.add_argument('--timemil_mDim', type=int, default=128,
                    help='TimeMIL: 嵌入维度 (推荐: 64-256)')
parser.add_argument('--timemil_dropout', type=float, default=0.2,
                    help='TimeMIL: Dropout率 (推荐: 0.1-0.3)')
parser.add_argument('--timemil_num_heads', type=int, default=8,
                    help='TimeMIL: 注意力头数 (推荐: 4-16)')
parser.add_argument('--timemil_inception_channels', type=int, default=32,
                    help='TimeMIL: Inception输出通道数 (推荐: 16-64)')

# Medformer 超参数
parser.add_argument('--medformer_d_model', type=int, default=128,
                    help='Medformer: 模型维度 (推荐: 64-256)')
parser.add_argument('--medformer_n_heads', type=int, default=8,
                    help='Medformer: 注意力头数 (推荐: 4-16)')
parser.add_argument('--medformer_e_layers', type=int, default=3,
                    help='Medformer: encoder层数 (推荐: 2-6)')
parser.add_argument('--medformer_d_ff', type=int, default=256,
                    help='Medformer: feed forward维度 (推荐: 128-512)')
parser.add_argument('--medformer_dropout', type=float, default=0.1,
                    help='Medformer: dropout率 (推荐: 0.1-0.3)')
parser.add_argument('--medformer_patch_len_list', type=str, default="16,32",
                    help='Medformer: patch长度列表，用逗号分隔 (推荐: "8,16,32")')
parser.add_argument('--medformer_augmentations', type=str, default="none",
                    help='Medformer: 数据增强类型，用逗号分隔 (可选: none,jittering,scaling,rotation)')
parser.add_argument('--medformer_activation', type=str, default="gelu",
                    help='Medformer: 激活函数 (推荐: gelu, relu)')
parser.add_argument('--medformer_output_attention', type=bool, default=False,
                    help='Medformer: 是否输出注意力权重')
parser.add_argument('--medformer_no_inter_attn', type=bool, default=False,
                    help='Medformer: 是否禁用inter attention')
parser.add_argument('--medformer_single_channel', type=bool, default=False,
                    help='Medformer: 是否单通道模式')

parser.add_argument('--chhander', type=bool, default=True)
parser.add_argument('--train_percentage', type=float, default=1.0, help='the ratio of training data')
parser.add_argument('--mode', type=str, default='base', help='exp mode')
parser.add_argument('--use_pretrained', type=str, default=None, help='使用预训练权重，可选: "auto" (自动下载), 或权重文件路径')
args, unknown = parser.parse_known_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()

def _is(name_prefix: str):
    return args.dataset == name_prefix or args.dataset.startswith(name_prefix + "_")

if _is("opp_24_12"):
    args.window_size = 24
    args.user_nums = 4
    args.class_num = 17
    args.node_num = 5
    args.node_dim = 9
    
    args.lr = 0.001

    args.epochs = 100
    args.batch_size = 512
    args.channel_dim = 32
    args.time_reduce_size = 8
    args.hid_dim = 128 
    
elif _is("opp_60_30"):
    args.window_size = 60
    args.user_nums = 4
    args.class_num = 17
    args.node_num = 5
    args.node_dim = 9
    args.intervals = 10 
    args.window = 6
    
    args.lr = 0.001
    args.epochs = 100
    args.batch_size = 512        
    
    args.channel_dim = 32
    args.time_reduce_size = 8
    args.hid_dim = 128     
    
elif _is("realworld_40_20"):
    args.window_size = 40   
    args.user_nums = 13
    args.class_num = 8
    args.node_num = 7
    args.node_dim = 9    
    
    args.lr = 0.001
    args.epochs = 100
    args.batch_size = 512

    
    args.channel_dim = 32
    args.time_reduce_size = 8
    args.hid_dim = 128
    
elif _is("realworld_100_50"):
    args.window_size = 100
    args.user_nums = 13
    args.class_num = 8
    args.node_num = 7
    args.node_dim = 9    
    
    args.lr = 0.001
    args.epochs = 100    
    args.batch_size = 512
    
    args.channel_dim = 32
    args.time_reduce_size = 8
    args.hid_dim = 128

elif _is("realdisp_40_20"):
    args.window_size = 40   
    args.user_nums = 10
    args.class_num = 33
    args.node_num = 9
    args.node_dim = 9
    
    args.lr = 0.001
    args.epochs = 100
    # args.batch_size = 512
    args.batch_size = 512

    
    args.channel_dim = 32
    args.time_reduce_size = 8
    args.hid_dim = 128 

elif _is("realdisp_100_50"):
    args.window_size = 100 
    args.user_nums = 10
    args.class_num = 33
    args.node_num = 9
    args.node_dim = 9  
    
    args.lr = 0.001
    args.epochs = 100
    args.batch_size = 512
    
    args.channel_dim = 32
    args.time_reduce_size = 8
    args.hid_dim = 128 

elif _is("skoda_right_78_39"):
    args.window_size = 78
    args.user_nums = 1
    args.class_num = 10
    args.node_num = 10
    args.node_dim = 3
    
    args.lr = 0.001
    args.epochs = 100
    args.batch_size = 512
    
    args.channel_dim = 32
    args.time_reduce_size = 8
    args.hid_dim = 128    

elif _is("skoda_right_196_98"):
    print('=======>skoda_right_196_98')
    args.window_size = 196
    args.user_nums = 1
    args.class_num = 10
    args.node_num = 10
    args.node_dim = 3
    
    args.lr = 0.001
    args.epochs = 100
    args.batch_size = 512
    
    args.channel_dim = 32
    args.time_reduce_size = 8
    args.hid_dim = 128