
import logging
import numpy as np
import os
import pathlib
import pandas as pd
import time
from configs import args
import h5py
from metric import GetFlopsAndParams,GetInferredSpeed
import re 

class UserMetrics:
    def __init__(self, user_id):
        self.user_id = user_id
        self.metrics = {'train_loss': [], 'test_acc': [], 'test_f1': []}

    def add_metrics(self, train_loss, test_acc, test_f1):
        self.metrics['train_loss'].append(train_loss)
        self.metrics['test_acc'].append(test_acc)
        self.metrics['test_f1'].append(test_f1)

    def __repr__(self):
        return f"User {self.user_id} metrics: {self.metrics}"

def write_result_to_csv(**kwargs):
    if not os.path.exists("runs/"):
        print('==>create runs file')
        os.mkdir("runs/")
    core_logging(**kwargs)

class Recorder(object):
    def __init__(self,args):
        self.args      = args
        self.save_alg  = self.args.dataset \
                +  "_" + self.args.model                        +  "_"  +  str(self.args.mode)            + 'm'\
                +  "_" + str(self.args.epochs)          + "e"   +  "_"  +  str(self.args.batch_size)      + 'b' \
                +  "_" + str(self.args.lr)   + "l"     
        self.choiced_mode()
        print(f'#####save file name:{self.save_alg}')
        self.save_path = f"./results/{self.args.mode}/"
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)
        self.rs_test_loss, self.rs_test_acc, self.rs_test_mf1 =   [], [], []
        
    def choiced_mode(self):
        self.eva_contain_method()

    # Ablation Exp
    def eva_contain_method(self):
        '''you must need a different symbol, like 'ab' '''
        TrackingVariableList = re.findall(r'\w+', getTrackingVariables(self.args.mode) )
        if TrackingVariableList != []:
            print(TrackingVariableList)
            Tracking = '_' + '_'.join([ '{' + f'{elem}' + '}'+ f'{elem}' for elem in TrackingVariableList]) 
            self.save_alg += Tracking.format(**vars(self.args))
        else:
            print('##############| Do not track any variables. |##############')

    def save_results(self,time):
        if not self.args.not_save_res:
            # setting
            save_alg = self.save_alg + "_" + str(time)
            if len(self.rs_test_acc) != 0:
                print(f"{save_alg}")
                with h5py.File( self.save_path + f'{save_alg}.h5', 'w') as hf:
                    hf.create_dataset('rs_test_loss', data=self.rs_test_loss)
                    hf.create_dataset('rs_test_acc', data=self.rs_test_acc)
                    hf.create_dataset('rs_test_mf1', data=self.rs_test_mf1)
                    hf.close()
            else:
                raise ValueError('please check your config or code')

    def get_all_data_value( self ):
        avg_test_loss   = np.zeros((self.args.times, self.args.epochs))
        avg_acc         = np.zeros((self.args.times, self.args.epochs))
        avg_mf1         = np.zeros((self.args.times, self.args.epochs))
        for i in range(self.args.times):
            alg  = self.save_alg
            alg += "_" + str(i)
            avg_test_loss[i,:],\
            avg_acc[i, :],          avg_mf1[i, :]  \
                = np.array(
                        self.simple_read_data(alg) )[: , :self.args.epochs]

        return avg_test_loss, avg_acc, avg_mf1

    def simple_read_data(self,alg):
        hf                  = h5py.File(self.save_path + f'{alg}.h5', 'r')
        rs_test_loss        = np.array(hf.get('rs_test_loss')[:])
        rs_test_acc         = np.array(hf.get('rs_test_acc')[:])
        rs_test_mf1         = np.array(hf.get('rs_test_mf1')[:])

        
        return  rs_test_loss, rs_test_acc, rs_test_mf1

    def read_alg(self,alg = None):
        if alg:
            if self.args.times == 1 :
                alg = alg + '_' + '1t'+ '_' + "avg"
            else:
                alg = alg + '_' + "avg"
            return alg
        else:
            if self.args.times == 1 :
                alg = self.save_alg + '_' + '1t'+ '_' + "avg"
            else:
                alg = self.save_alg + '_' + "avg"
            return alg


    def average_data(self, 
                     model,
                     TestAcc,
                     TestmF1,
                     not_writer     = False , 
                     model_state    = None  ,
                     inference_time = 500):
        # rs_test_loss , rs_test_acc, rs_test_mf1 = self.get_all_data_value()
        # glob_test_loss      = np.average(rs_test_loss, axis=0)
        # glob_test_acc       = np.average(rs_test_acc, axis=0)
        # glob_test_mf1       = np.average(rs_test_mf1,axis=0)
        if model._get_name() in ['HARMamba']:
            inferredspeed   =  0
            Macs , Params   =  0,0
        else:
            inferredspeed       =  GetInferredSpeed(    self.args.dataset,model,inference_time, is_sup = True    ) 
            # Macs , Params       =  GetFlopsAndParams(   self.args.dataset,model,is_sup=True)
            Macs , Params       =  GetFlopsAndParams(  self.args.dataset,model,is_sup=False)


        if not not_writer:
            # assert  isinstance(self.rs_test_acc,list) and self.rs_test_acc != [] 
            write_result_to_csv(
                            **vars(self.args),
                            path                =   'result.csv',
                            macs                =   Macs,
                            params              =   Params,
                            TestAcc             =   TestAcc,
                            TestmF1             =   TestmF1,
                            inferredspeed       =   inferredspeed,  # 添加inferredspeed参数
                            )

        # alg = self.read_alg()

        # if (len(glob_test_acc) != 0) :
        #     with h5py.File( self.save_path + f'{alg}.h5', 'w') as hf:
        #         hf.create_dataset('rs_test_loss', data=self.rs_test_loss)
        #         hf.create_dataset('rs_test_acc', data=self.rs_test_acc)
        #         hf.create_dataset('rs_test_mf1', data=self.rs_test_mf1)
        #         hf.close()
                

def initialize_logger(file_dir):
    """Print the results in the log file."""
    # Get the root logger
    logger = logging.getLogger()
    
    # Check if handlers are already present and remove them
    if logger.hasHandlers():
        logger.handlers.clear()
    
    # Create file handler
    fhandler = logging.FileHandler(filename=file_dir, mode='a')
    
    # Optionally create console handler
    chhander = logging.StreamHandler() if args.chhander else None
    
    # Create formatter and set it to the handlers
    formatter = logging.Formatter(fmt='[%(asctime)s]  %(message)s', datefmt ='%m-%d %H:%M')
    fhandler.setFormatter(formatter)
    if args.chhander:
        chhander.setFormatter(formatter)
    
    # Add handlers to the logger
    logger.addHandler(fhandler)
    if args.chhander:
        logger.addHandler(chhander)
    
    # Set logging level
    logger.setLevel(logging.INFO)
    
    return logger


def record_result(result, epoch, acc, mf1,wf1 , c_mat , record_flag = 'best_test'):
    """ Record evaluation results."""
    if record_flag == 'best_test':
        result.write('\n\nTest (Best) | accuracy: {:.4f}, mF1: {:.4f}, epoch{}\n'.format(acc, mf1,wf1,epoch ))
        result.write(np.array2string(c_mat))
        result.flush()
        result.close
    elif record_flag == 'final_test':
        result.write('\n\nTest (Final) | accuracy: {:.4f}, mF1: {:.4f}\n'.format(acc, mf1))
    else:
        raise NotImplementedError
    

def add_Variables(results,BaseLoggingText,BaseLoggingVariables,TrackingVariables,kwargs):
    if not results.exists():
            results.write_text(
                BaseLoggingText + TrackingVariables
            )

    now = time.strftime("%m-%d-%y_%H:%M:%S")

    with open(results, "a+") as f:
            f.write(
                (
                    BaseLoggingVariables + re.sub(r"\w+", r"{\g<0>}", TrackingVariables ) 

                ).format(now=now, **kwargs)
            )

def getTrackingVariables(mode):
    print(mode)
    if mode == 'base':
        TrackingVariables =  "\n"
    elif mode =='modeling_ab':
        TrackingVariables =  ", modeling_type\n"
    elif mode =='sampling':
        TrackingVariables =  ", train_percentage\n"
    elif mode =='aug':
        TrackingVariables =  ", aug_type\n"
    else:
        TrackingVariables =  '\n'
    return TrackingVariables

def core_logging(**kwargs):
    results                 = pathlib.Path("runs") / "{mode}_{path}".format( args.mode ,**kwargs)
    BaseLoggingText         = 'Time, DataSet, Model, MODE, Epochs, Batch_Size, lr, Weight_Decay, Macs, Params, times, TestAcc, TestmF1, Inferredspeed'
    BaseLoggingVariables    = '{now}, {dataset}, {model}, {mode}, {epochs}, {batch_size}, {lr}, {weight_decay}, {macs}, {params}, {times}, {TestAcc}, {TestmF1}, {inferredspeed}'
    TrackingVariables       = getTrackingVariables(args.mode)
    add_Variables(results,BaseLoggingText,BaseLoggingVariables,TrackingVariables,kwargs)