# Scharr 算子：固定 3×3 卷积核，用于边缘梯度计算（阶段一第三步）
import torch
import torch.nn as nn
import torch.nn.functional as F


# Scharr 水平方向固定卷积核
SCHARR_X = torch.tensor([
    [-3,  0,  3],
    [-10, 0, 10],
    [-3,  0,  3],
], dtype=torch.float32)

# Scharr 垂直方向固定卷积核
SCHARR_Y = torch.tensor([
    [-3, -10, -3],
    [ 0,   0,  0],
    [ 3,  10,  3],
], dtype=torch.float32)


class ScharrOperator(nn.Module):
    """Scharr 固定卷积算子。
    输入：单通道图 (B,1,H,W) 或 (B,C,H,W)
    输出：梯度幅值图 (B,1,H,W)，每个像素 = sqrt(gx² + gy²)
    """
    def __init__(self):
        super().__init__()
        # 将固定核扩展为 4D 卷积权重: (out_channels, in_channels, kh, kw) = (2, 1, 3, 3)
        weight_x = SCHARR_X.view(1, 1, 3, 3)
        weight_y = SCHARR_Y.view(1, 1, 3, 3)
        weight = torch.cat([weight_x, weight_y], dim=0)  # (2, 1, 3, 3)
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            grad_mag: (B, C, H, W) 每个通道的梯度幅值
        """
        B, C, H, W = x.shape
        # 将 (B, C, H, W) 展开为 (B*C, 1, H, W) 以便分组卷积
        x_flat = x.reshape(B * C, 1, H, W)

        # 用 (2, 1, 3, 3) 核做卷积，输出 (B*C, 2, H, W)，groups=1
        grad = F.conv2d(x_flat, self.weight, padding=1)  # (B*C, 2, H, W)
        gx = grad[:, 0:1]  # (B*C, 1, H, W)
        gy = grad[:, 1:2]  # (B*C, 1, H, W)
        grad_mag = torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-8)  # (B*C, 1, H, W)
        grad_mag = grad_mag.reshape(B, C, H, W)
        return grad_mag

    def _compute_grad(self, x):
        B, C, H, W = x.shape
        x_flat = x.reshape(B * C, 1, H, W)
        grad = F.conv2d(x_flat, self.weight, padding=1)
        gx = grad[:, 0:1].reshape(B, C, H, W)
        gy = grad[:, 1:2].reshape(B, C, H, W)
        return gx, gy

    def dx(self, x):
        gx, _ = self._compute_grad(x)
        return gx

    def dy(self, x):
        _, gy = self._compute_grad(x)
        return gy


def scharr_grad(x: torch.Tensor) -> torch.Tensor:
    """函数式接口，供快速调用。"""
    op = ScharrOperator()
    # 将 op 移到 x 所在设备
    op = op.to(x.device)
    return op(x)
