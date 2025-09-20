import warnings
warnings.filterwarnings("ignore")
import os
from configs import args
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

import time
import torch
torch.cuda.set_device(args.gpu)

import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import numpy as np
from utils import *
import models
import sklearn.metrics as metrics
import random
import pandas as pd
from logger import initialize_logger, Recorder, UserMetrics
from sklearn.metrics import confusion_matrix

def set_seed(seed):
    # fix seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

def dict_to_markdown(d, max_str_len=120):
    # convert list into its str representation
    d = {k: v.__repr__() if isinstance(v, list) else v for k, v in d.items()}
    # truncate string that is longer than max_str_len
    if max_str_len is not None:
        d = {k: v[-max_str_len:] if isinstance(v, str) else v for k, v in d.items()}
    return pd.DataFrame(d, index=[0]).transpose().to_markdown()

rel_rec, rel_send = edge_init(args.node_num, args.cuda)

def train(model, logger, train_loader, test_loader, optimizer, criterion, scheduler, epoch, eva_metrics, user_metrics):
    t = time.time()
    loss_train = []
    model.train()
    for batch_idx, (data, label) in enumerate(train_loader):
        if data.shape[0] == 1:
            continue
        # print(f"data形状: {data.shape}")
        if args.cuda:
            data, label = data.cuda(), label.cuda()
        optimizer.zero_grad()
        if args.model in ['DynamicWHAR','DynamicWHAR_CBRM']:
            output = model(data, rel_rec, rel_send)
        elif args.model == 'FC_STGNN':
            output = model(data)
        else:
            output = model(data)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()
        loss_train.append(loss.data.item())

    scheduler.step()

    correct1    = 0
    size        = 0
    predicts    = []
    labelss     = []
    loss_val    = []
    model.eval()

    for batch_idx, (data, label) in enumerate(test_loader):
        if data.shape[0] == 1:
            continue

        if args.cuda:
            data, label = data.cuda(), label.cuda()
        if args.model == 'DynamicWHAR':
            output  = model(data, rel_rec, rel_send)
        elif args.model == 'FC_STGNN':
            output  = model(data)
        else:
            output  = model(data)
        test_loss   = criterion(output, label)
        pred1       = output.data.max(1)[1]
        k           = label.data.size()[0]
        correct1    += pred1.eq(label.data).cpu().sum()
        size        += k
        labels      = label.cpu().numpy()
        labelss     += list(labels)
        pred1s      = pred1.cpu().numpy()
        predicts    += list(pred1s)

        loss_val.append(test_loss.data.item())

    test_acc = 1. * correct1.float().item() / size
    test_f1 = metrics.f1_score(labelss, predicts, average='macro')

    if test_f1 > eva_metrics['Best_F1']:
        logger.info(f'========================# New Best F1:{test_f1} #=========================')
        eva_metrics['Best_F1'] = test_f1
        eva_metrics['ACC'][f't{args.t}'][args.user_num] = test_acc
        eva_metrics['F1'][f't{args.t}'][args.user_num] = test_f1

    user_metrics.add_metrics(np.mean(loss_train), test_acc, test_f1)

    if epoch % 25 == 0:
        logger.info('\n')
        logger.info(f"###############################|  Time:{args.t}  |##############################################\n==>Cross-Person Best ACC is {eva_metrics['ACC'][f't{args.t}']}\n==>Cross-Person Best F1  is {eva_metrics['F1'][f't{args.t}']}")
        logger.info('#########################################################################################')
        logger.info('\n')
    logger.info(f'Epoch: {epoch:04d} train_loss: {np.mean(loss_train):.6f} test_loss: {np.mean(loss_val):.6f} test_acc:{test_acc:.6f} test_f1: {test_f1:.6f} time: {time.time() - t:.4f}s')

    # save final model
    if epoch == args.epochs - 1 :
        torch.save( model.state_dict(), os.path.join( args.save_folder, 'final.pth' ) )
        #NOTE save final confusion matrix 
        CM = confusion_matrix(labelss, predicts)
        np.save(os.path.join(args.save_folder,'FinalConMat.npy') , CM )


def GetModel():
    if args.model in ['DynamicWHAR','DynamicWHAR_CBRM']:
        model = getattr(models, args.model)(node_num=args.node_num,
                                            node_dim=args.node_dim,
                                            window_size=args.window_size,
                                            channel_dim=args.channel_dim,
                                            time_reduce_size=args.time_reduce_size,
                                            hid_dim=args.hid_dim,
                                            class_num=args.class_num)
    elif args.model == 'FC_STGNN':
        model = getattr(models, args.model)(data_name=args.dataset)
    elif args.model == 'PatchTST':
        model = getattr(models, args.model)(node_num=args.node_num,
                                            node_dim=args.node_dim,
                                            window_size=args.window_size,
                                            class_num=args.class_num)
    elif args.model == 'TimeMIL':
        # TimeMIL 超参数配置
        timemil_params = {
            'node_num': args.node_num,
            'node_dim': args.node_dim,
            'window_size': args.window_size,
            'class_num': args.class_num,
            'mDim': getattr(args, 'timemil_mDim', 64),  # 嵌入维度  #128
            'dropout': getattr(args, 'timemil_dropout', 0.2),  # Dropout率
            'num_heads': getattr(args, 'timemil_num_heads', 8),  # 注意力头数
            'inception_out_channels': getattr(args, 'timemil_inception_channels', 16),  # Inception输出通道   32
        }
        model = getattr(models, args.model)(**timemil_params)
    elif args.model == 'Medformer':
        # Medformer 超参数配置
        medformer_params = {
            'node_num': args.node_num,
            'node_dim': args.node_dim,
            'window_size': args.window_size,
            'class_num': args.class_num,
            'd_model': getattr(args, 'medformer_d_model', 128),  # 模型维度
            'n_heads': getattr(args, 'medformer_n_heads', 8),  # 注意力头数
            'e_layers': getattr(args, 'medformer_e_layers', 3),  # encoder层数
            'd_ff': getattr(args, 'medformer_d_ff', 256),  # feed forward维度
            'dropout': getattr(args, 'medformer_dropout', 0.1),  # dropout率
            'patch_len_list': getattr(args, 'medformer_patch_len_list', "16,32"),  # patch长度列表
            'augmentations': getattr(args, 'medformer_augmentations', "none"),  # 数据增强
            'activation': getattr(args, 'medformer_activation', "gelu"),  # 激活函数
            'output_attention': getattr(args, 'medformer_output_attention', False),  # 是否输出注意力权重
            'no_inter_attn': getattr(args, 'medformer_no_inter_attn', False),  # 是否禁用inter attention
            'single_channel': getattr(args, 'medformer_single_channel', False)  # 是否单通道模式
        }
        model = getattr(models, args.model)(**medformer_params)
    elif args.model == 'UniMTS_STGCN':
        # UniMTS ST-GCN 配置
        if args.use_pretrained is not None:
            # 使用预训练权重
            model = getattr(models, 'UniMTS_STGCN_Pretrained')(
                node_num=args.node_num,
                node_dim=args.node_dim,
                window_size=args.window_size,
                class_num=args.class_num,
                pretrained_path=args.use_pretrained
            )
        else:
            # 随机初始化
            model = getattr(models, 'UniMTS_STGCN_Simplified')(
                node_num=args.node_num,
                node_dim=args.node_dim,
                window_size=args.window_size,
                class_num=args.class_num
            )
    else:
        # 兼容不同模型签名：优先尝试传 data_name，不支持则回退为无该参数
        ModelCls = getattr(models, args.model)
        try:
            model = ModelCls(data_name=args.dataset)
        except TypeError:
            model = ModelCls()
    if args.cuda:
        model.cuda()
    return model

def main(eva_metrics):
    print(f'======================                   seed:{args.seed}                        ============================')
    set_seed(args.seed)
    all_user_metrics = []

    for subject in range(args.user_nums):
        print(dict_to_markdown(vars(args)))
        args.user_num = subject
        
        args.save_folder = os.path.join(args.model_path, args.dataset, args.model, args.mode , str(args.user_num) )
        if not os.path.isdir(args.save_folder):
            os.makedirs(args.save_folder)
        # logging    
        log_dir         = os.path.join(args.save_folder, 'train.log')
        logger          = initialize_logger(log_dir)
        user_metrics    = UserMetrics(subject)
        model           = GetModel()
        eva_metrics['Best_ACC'] = 0
        eva_metrics['Best_F1']  = 0
        optimizer   = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        lambda1     = lambda epoch: args.Scheduling_lambda ** epoch
        scheduler   = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda1)
        criterion   = nn.CrossEntropyLoss()
        train_loader, test_loader = load_data(name=args.dataset, batch_size=args.batch_size, test_user=subject, train_percentage=args.train_percentage, model_name=args.model)
        
        for epoch in range(args.epochs):
            train(model, logger, train_loader, test_loader, optimizer, criterion, scheduler, epoch, eva_metrics, user_metrics)
        
        # Save the user metrics after training is done
        # logger.info(f"User {subject} metrics: {user_metrics}")
        all_user_metrics.append(user_metrics)

    return model, all_user_metrics

if __name__ == '__main__':
    recorder                = Recorder(args)
    eva_metrics             = {}
    eva_metrics['ACC']      = {}
    eva_metrics['F1']       = {}
    eva_metrics['ACC_Avg']  = {}
    eva_metrics['F1_Avg']   = {}

    all_metrics = []

    for t in range(args.times):
        args.seed   = [1, 2, 4][t]
        args.t      = t

        eva_metrics['ACC'][f't{t}'] = [0 for i in range(args.user_nums)]
        eva_metrics['F1'][f't{t}']  = [0 for i in range(args.user_nums)]

        model,  user_metrics    =   main(eva_metrics)

        eva_metrics['ACC_Avg'][f't{t}'] = np.mean(eva_metrics['ACC'][f't{t}'])
        eva_metrics['F1_Avg'][f't{t}']  = np.mean(eva_metrics['F1'][f't{t}'])

        print(f"Cross-Person Accuracy is {eva_metrics['ACC_Avg']}")
        print(f"Cross-Person F1-Score is {eva_metrics['F1_Avg']}")
        all_metrics.append(user_metrics)
    
    print(eva_metrics['ACC'].values())
    all_acc_values  = np.mean( np.array( [v for v in eva_metrics['ACC'].values()] ) , axis=0 )
    all_f1_values   = np.mean( np.array( [v for v in eva_metrics['F1'].values()] ) , axis=0)
    print("User Acc List:", all_acc_values)
    print("User F1 List:", all_f1_values)

    avg_acc_string = str(f"{np.mean(list(eva_metrics['ACC_Avg'].values()))} ± {np.std(list(eva_metrics['ACC_Avg'].values()))}")
    print(f"Averaged Accuracy is {avg_acc_string}")
    avg_f1_string = str(f"{np.mean(list(eva_metrics['F1_Avg'].values()))} ± {np.std(list(eva_metrics['F1_Avg'].values()))}")
    print(f"Averaged F1-Score is {avg_f1_string}")
    recorder.average_data(model,TestAcc=avg_acc_string,TestmF1=avg_f1_string)

    # Initialize the CSV file with headers if it does not exist

    csv_file = 'runs/user_acc_f1_scores.csv'
    if not os.path.isfile(csv_file):
        acc_f1_df = pd.DataFrame(columns=['Model','MODE','Modeling_type', 'User', 'Accuracy', 'F1_Score'])
        acc_f1_df.to_csv(csv_file, index=False)

    # Append data to the CSV file
    acc_f1_df = pd.DataFrame({
        'model':args.model,
        'MODE':args.mode,
        'Modeling_type':args.modeling_type,
        'User': [f'User_{i+1}' for i in range(args.user_nums)],
        'Accuracy':all_acc_values,
        'F1_Score': all_f1_values
    })
    acc_f1_df.to_csv(csv_file, mode='a', header=False, index=False)

    # Save or print all user metrics
    # for t, uer_metrics in enumerate(all_metrics):
    #     print(f"Metrics for t={t}:")
    #     for user_metric in uer_metrics:
    #         print(user_metric)
