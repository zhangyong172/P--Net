# Stage 5：后段 Transformer —— 交叉注意力融合后再做自注意力
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from attention import MultiHeadSelfAttention


class FeedForward(nn.Module):
    def __init__(self, dim=256, hidden_dim=1024, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim=256, num_heads=8, ff_hidden=1024, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim=dim, num_heads=num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim=dim, hidden_dim=ff_hidden, dropout=dropout)
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class Stage5_RearTransformer(nn.Module):
    def __init__(self, dim=256, num_heads=8, num_layers=4, ff_hidden=1024, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(dim=dim, num_heads=num_heads, ff_hidden=ff_hidden, dropout=dropout)
            for _ in range(num_layers)
        ])
    def forward(self, x):
        B, N, D = x.shape
        Npp = N // 3
        # Fuse batch and paper dims for parallel processing: (B*3, Npp, D)
        pt = x.view(B * 3, Npp, D)
        for layer in self.layers:
            pt = layer(pt)
        return pt.view(B, N, D)
