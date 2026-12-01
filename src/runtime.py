import random
import numpy as np
import torch

def setup(seed,device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    if device=='cpu': torch.set_num_threads(min(4,torch.get_num_threads()))
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    return torch.device(device)
