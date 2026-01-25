import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class GATEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, out_dim=64, heads=4):
        super().__init__()
        self.gat1 = GATConv(in_dim, hidden_dim, heads=heads, concat=True)
        self.gat2 = GATConv(hidden_dim * heads, out_dim, heads=1, concat=False)

    def forward(self, x, edge_index):
        h = self.gat1(x, edge_index)
        h = F.elu(h)
        h = self.gat2(h, edge_index)
        return h

class RipplePredictor(nn.Module):
    def __init__(self, q_dim, v_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(q_dim + v_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, q_vec, v_vec):
        """
        q_vec: [batch, q_dim]
        v_vec: [batch, v_dim]
        Returns: [batch]
        """
        x = torch.cat([q_vec, v_vec], dim=1)
        return self.net(x).squeeze(1)
