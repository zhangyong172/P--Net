# Stage 3：前段 Transformer，对每张纸的 token 序列单独做自注意力编码
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from attention import MultiHeadSelfAttention


class FeedForward(nn.Module):
    """标准 FFN：256 -> 1024 -> 256，GELU 激活"""
    def __init__(self, dim: int = 256, hidden_dim: int = 1024, dropout: float = 0.0):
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
    """单层 Transformer Block：自注意力 + FFN，均带残差与 LayerNorm"""
    def __init__(self, dim: int = 256, num_heads: int = 8, ff_hidden: int = 1024, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim=dim, num_heads=num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim=dim, hidden_dim=ff_hidden, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class Stage3_FrontTransformer(nn.Module):
    """P2-Net 阶段三：前段 Transformer。
    输入：token 序列 (B, 768, 256) 来自阶段二
    输出：增强后的 token 序列 (B, 768, 256)
    做法：将 768 个 token 按纸拆分 (每张纸 256 个)，共享权重各自过 4 层 TransformerBlock，
          然后重新拼接回 (B, 768, 256)。
    """
    def __init__(self, dim: int = 256, num_heads: int = 8, num_layers: int = 4,
                 ff_hidden: int = 1024, dropout: float = 0.0):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            TransformerBlock(dim=dim, num_heads=num_heads, ff_hidden=ff_hidden, dropout=dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 768, 256) 拼接好的 token 序列（纸0 + 纸1 + 纸2）
        Returns:
            out: (B, 768, 256)
        """
        B, N, D = x.shape
        Npp = N // 3  # tokens per paper

        # Fuse batch and paper dims for parallel processing: (B*3, Npp, D)
        pt = x.view(B * 3, Npp, D)
        for layer in self.layers:
            pt = layer(pt)
        return pt.view(B, N, D)
