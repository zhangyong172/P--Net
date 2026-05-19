# 自定义实例归一化：只除以标准差，不减均值，不做仿射变换（阶段一第四步）
import torch
import torch.nn as nn


class InstanceNormStdOnly(nn.Module):
    """只除以标准差的实例归一化。
    输入：(B, C, H, W)
    输出：(B, C, H, W)，每个样本每个通道独立除以该通道所有像素的标准差。
    不减均值，不乘 gamma，不加 beta。
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        # 计算每个样本每个通道的标准差，形状 (B, C, 1, 1)
        std = x.std(dim=[2, 3], keepdim=True, unbiased=False)
        # 防止除零
        std = std.clamp(min=self.eps)
        return x / std
