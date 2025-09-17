import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear
import scipy.sparse as sp
from torch_geometric.nn import GATConv

from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.nn import GATConv,  BatchNorm # noqa
import torch.nn as nn
from torch_geometric.nn import GINConv,  BatchNorm
from torch.nn import Sequential as Seq, Linear as Lin, ReLU
from torch_geometric.nn import GCNConv, SAGEConv,GraphConv,ChebConv
from torch_geometric.utils import *
from torch_geometric.nn.conv import MessagePassing
from typing import Optional
from torch import Tensor
from torch.nn import Parameter
import math

from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import zeros
from torch_geometric.typing import OptTensor
from torch_geometric.utils import get_laplacian

def sparse_matrix_to_edge_index(matrix):
    """
    Convertit une matrice sparse scipy en un tenseur edge_index de forme (2, E)
    """
    if not sp.isspmatrix_coo(matrix):
        matrix = matrix.tocoo()
    edge_index = torch.tensor([matrix.row, matrix.col], dtype=torch.long)
    return edge_index.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

class CNN(torch.nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=128, out_channels=64, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=1, kernel_size=1)
    def forward(self, feature):
        x = feature.unsqueeze(dim=2)
        x = F.dropout(x, training=self.training)
        x = F.relu(self.conv1(x))
        x = F.dropout(x,training=self.training)
        x = self.conv2(x)
        x = x.squeeze().unsqueeze(dim=1)

        return x

class CNN(torch.nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=128, out_channels=64, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=1, kernel_size=1)
    def forward(self, feature):
        x = feature.unsqueeze(dim=2)
        x = F.dropout(x, training=self.training)
        x = F.relu(self.conv1(x))
        x = F.dropout(x,training=self.training)
        x = self.conv2(x)
        x = x.squeeze().unsqueeze(dim=1)

        return x

class CNN1(torch.nn.Module):
    def __init__(self):
        super(CNN1, self).__init__()
        self.conv = nn.Conv2d(in_channels=10, out_channels=1, kernel_size=3,padding=1)
    def forward(self, feature):
        x = feature.unsqueeze(dim=0)
        x = F.dropout(x,training=self.training)
        x = self.conv(x)
        x = x.squeeze().unsqueeze(dim=1)

        return x
class MLP(torch.nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.lin1 = Linear(64, 128)     # pan-cancer
        # self.lin1 = Linear(19, 128)     # specific cancer,e.g.luad
        self.lin2 = Linear(128, 32)
        self.lin3 = Linear(32, 1)
    def forward(self, feature):
        x = F.dropout(feature, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, training=self.training)
        x = F.relu(self.lin2(x))
        x = F.dropout(x, training=self.training)
        x = self.lin3(x)

        return x

class MLPMixer(nn.Module):
    def __init__(self):
        super(MLPMixer, self).__init__()
        self.norm1 = nn.LayerNorm(64)
        self.mlp1 = nn.Sequential(
            nn.Linear(64, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64)
        )
        self.norm2 = nn.LayerNorm(64)
        self.mlp2 = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1)
        )

    def forward(self, x):  # x : [batch_size, 64]
        residual = x
        x = self.norm1(x)
        x = self.mlp1(x)
        x = x + residual

        x = self.norm2(x)
        x = self.mlp2(x)

        return x  # [batch_size, 1]
