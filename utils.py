import torch
import torch.nn as nn
import sys
import torchaudio
import torch.optim as opt
import random

 
def WarmupExpLR(optimizer, warmup_steps, total_steps, lr_max, lr_min):
    def lr_lambda(step):
        if step < warmup_steps:
            return lr_min + (lr_max - lr_min) * step / warmup_steps
        else:
            decay_rate = (lr_min / lr_max) ** (1 / (total_steps - warmup_steps))
            return lr_max * (decay_rate ** (step - warmup_steps))
        
    return opt.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class WeightedSumLayers(nn.Module):
    def __init__(self, num_layers):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(num_layers))

    def forward(self, hidden_states):
        weights = self.weights.view(1,-1,1,1) # b, n_layers, seq_len, hidden_dim
        weighted_sum = torch.sum(hidden_states * weights, dim=1)
        return weighted_sum / self.weights.sum()
    