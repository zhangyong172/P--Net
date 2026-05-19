# 多头自注意力与交叉注意力模块（阶段三/四/五共用）
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """标准多头自注意力。Q=K=V 来自同一输入。使用 F.scaled_dot_product_attention (Flash Attention)。"""
    def __init__(self, dim: int = 256, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout_p = dropout

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(self.dropout(out))


class CrossAttention(nn.Module):
    """交叉注意力：Q 来自一张纸，K/V 来自另两张纸。
    支持窗口约束（切比雪夫距离 ≤ window_size）。使用 F.scaled_dot_product_attention。
    """
    def __init__(self, dim: int = 256, num_heads: int = 8, window_size: int = 2, dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.dropout_p = dropout

        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

        self._cached_mask = None

    def _get_window_mask(self, Nq: int, Nkv: int, device) -> torch.Tensor:
        """Lazy-build boolean window mask. True = blocked. Cached per shape."""
        if self.window_size is None or self.window_size <= 0:
            return None
        if self._cached_mask is not None and self._cached_mask.shape[-2:] == (Nq, Nkv):
            return self._cached_mask.to(device)
        grid = int(Nq ** 0.5)
        coords = torch.stack(
            torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing='ij'), dim=-1
        ).view(-1, 2).float()
        kv_coords = coords.repeat(2, 1)
        dist = (coords[:, None, :] - kv_coords[None, :, :]).abs().max(dim=-1)[0]
        self._cached_mask = (dist > self.window_size).unsqueeze(0).unsqueeze(0)
        return self._cached_mask.to(device)

    def forward(self, q_tokens: torch.Tensor, kv_tokens: torch.Tensor) -> torch.Tensor:
        B, Nq, _ = q_tokens.shape
        _, Nkv, _ = kv_tokens.shape

        q = self.q_proj(q_tokens).reshape(B, Nq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(kv_tokens).reshape(B, Nkv, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(kv_tokens).reshape(B, Nkv, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn_mask = self._get_window_mask(Nq, Nkv, q.device)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, Nq, self.dim)
        return self.proj(self.dropout(out))
