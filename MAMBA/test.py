import torch
import torch.nn as nn
from mamba import Mamba, MambaConfig
import time
import numpy as np

config  = MambaConfig(d_model=16, n_layers=2)
# model   = Mamba(config)
model = nn.Conv1d(16,128,kernel_size=5)
B, L, D = 2, 64, 16
x = torch.randn(B, L, D)
def GetInferredSpeed(model,times):
    each_times = []
    model.eval()
    for i in range(times):
        start_time = time.time()
        model(x)
        stop_time = time.time()
        each_times.append((stop_time-start_time))
    return np.mean(each_times)
print(f'{GetInferredSpeed(model,500)} s')
