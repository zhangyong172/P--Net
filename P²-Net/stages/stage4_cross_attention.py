# Stage 4：交叉注意力瓶颈 —— 每张纸作为Q，查另外两张纸拼接的K/V
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from attention import CrossAttention


class Stage4_CrossAttentionBottleneck(nn.Module):
    """P2-Net 阶段四：纸间交叉注意力。
    输入：token 序列 (B, 768, 256) 来自阶段三
    输出：融合后的 token 序列 (B, 768, 256)
    """
    def __init__(self, dim: int = 256, num_heads: int = 8, window_size: int = 2, dropout: float = 0.0):
        super().__init__()
        self.cross_attn_0 = CrossAttention(dim=dim, num_heads=num_heads,
                                           window_size=window_size, dropout=dropout)
        self.cross_attn_1 = CrossAttention(dim=dim, num_heads=num_heads,
                                           window_size=window_size, dropout=dropout)
        self.cross_attn_2 = CrossAttention(dim=dim, num_heads=num_heads,
                                           window_size=window_size, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        Npp = N // 3
        p0 = x[:, 0:Npp, :]
        p1 = x[:, Npp:2*Npp, :]
        p2 = x[:, 2*Npp:3*Npp, :]

        out_0 = self.cross_attn_0(p0, torch.cat([p1, p2], dim=1))
        out_1 = self.cross_attn_1(p1, torch.cat([p0, p2], dim=1))
        out_2 = self.cross_attn_2(p2, torch.cat([p0, p1], dim=1))

        return torch.cat([out_0, out_1, out_2], dim=1)
