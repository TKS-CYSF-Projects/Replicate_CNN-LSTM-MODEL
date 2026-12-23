# model.py
#CNN = local feature extractor.
#LST = temporal dependency learner.
#Attention = focuses on key timesteps.
#FC layer = classifier


import torch
import torch.nn as nn
import torch.nn.functional as F

import os
import random
import numpy as np


# Fix random seeds
# Setting these seeds ensures that anyone can copy the code and get the same results, good for scientific reproducability
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.mps.manual_seed(seed)

    # Ensure deterministic behaviour
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

class Attention(nn.Module):
    """Simple attention mechanism"""
    def __init__(self, hidden_dim):
        super(Attention,self).__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        #x: [batch_size, seq_len, hidden_dim]
        weights = torch.softmax(self.attn(x), dim=1)
        out = (x * weights).sum(dim=1)
        return out

class HybridModel(nn.Module):
    def __init__(self, input_channels, cnn_channels, lstm_hidden, lstm_layers, num_classes):
        super(HybridModel, self).__init__()

        # [batch, input_channels, seq_len]
        # 1D CNN for temporal patterns
        self.cnn = nn.Sequential(
            nn.Conv1d(input_channels, cnn_channels, kernel_size=3, padding=1), # feature extractor
            nn.ReLU(), # Introduces nonlinearality
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(32) #Reduce to fixed sequence length
        )


        # [batch, seq_len, input_channels]
        # LSTM for sequence modeling
        self.lstm = nn.LSTM(input_size=cnn_channels, # features per timestep (from cnn output)
                            hidden_size=lstm_hidden, # number of hidden unites in each LSTM cell
                            num_layers=lstm_layers, # how many stacked LSTM layers
                            batch_first=True, # input/output format: [batch, seq_len, features]
                            bidirectional=True) # captures both past and future context

        # Attention
        self.attention = Attention(lstm_hidden * 2)  # as 1stm is bidictional
        #Classifier
        self.fc = nn.Linear(lstm_hidden * 2, num_classes)

    def forward(self, x):
        # x : [batch_size, seq_len, input_channels]

        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)

        lstm_out, _ = self.lstm(x)
        attn_out = self.attention(lstm_out)

        out = self.fc(attn_out)
        return out