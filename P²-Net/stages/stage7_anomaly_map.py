# Stage 7：异常图 —— 基于偏移场计算异常分数
import torch
import torch.nn as nn
import torch.nn.functional as F


class Stage7_AnomalyMap(nn.Module):
    """P2-Net 阶段七：计算异常图。
    输入：原始 papers (B, 3, H, W) + 偏移场 (B, 3, 2, H, W)
    输出：异常图 (B, 3, H, W)
    """
    def __init__(self, sigma=4.0):
        super().__init__()
        self.sigma = sigma
        ksize = int(2 * sigma + 1) | 1
        self.register_buffer('_gauss_kernel', self._make_kernel(ksize, sigma), persistent=False)

    @staticmethod
    def _make_kernel(size, sigma):
        x = torch.arange(size).float() - size // 2
        g1d = torch.exp(-0.5 * (x / sigma) ** 2)
        g2d = g1d[:, None] * g1d[None, :]
        return (g2d / g2d.sum()).view(1, 1, size, size)

    def forward(self, papers, offset_field):
        B, C, H, W = papers.shape

        # Base grid (H, W, 2)
        gy, gx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=papers.device),
            torch.linspace(-1, 1, W, device=papers.device),
            indexing='ij'
        )
        base_grid = torch.stack([gx, gy], dim=-1)  # (H, W, 2)

        # Offset in normalized coords
        offset_norm = offset_field.permute(0, 1, 3, 4, 2) / (H / 2.0)
        warp_grid = (base_grid + offset_norm).reshape(B * C, H, W, 2)

        papers_flat = papers.reshape(B * C, 1, H, W)
        warped = F.grid_sample(papers_flat, warp_grid, align_corners=True, mode='bilinear', padding_mode='zeros')
        anomaly_map = (papers - warped.reshape(B, C, H, W)).abs()

        # Gaussian smooth (grouped per channel)
        anomaly_flat = anomaly_map.reshape(B * C, 1, H, W)
        smoothed = F.conv2d(anomaly_flat, self._gauss_kernel, padding=(int(2 * self.sigma + 1) | 1) // 2)
        return smoothed.reshape(B, C, H, W)
