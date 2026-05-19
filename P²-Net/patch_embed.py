# Patch 划分与投影模块（阶段二使用）：16×16 滑窗，将三张纸同时划分为 patch 并线性投影
import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    """三纸共享的 Patch 划分与投影。
    对每张纸独立用同一个 Conv2d 做 16×16 滑窗（步长16），将 16×16=256 个像素值
    线性投影到 embed_dim 维。三张纸共享权重，各自得到 16×16=256 个 token。
    输出拼接为 (B, 3*256, embed_dim) 即 (B, 768, embed_dim)。
    """
    def __init__(self, embed_dim: int = 256, patch_size: int = 16):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        # 单通道输入，输出 embed_dim 个通道，相当于每个 16×16 patch → embed_dim 向量的线性投影
        self.proj = nn.Conv2d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) 三张纸（阶段一输出）
        Returns:
            tokens: (B, 3 * num_patches, embed_dim) 即 (B, 768, 256)
            排列顺序：先纸0的256个token（按行展开），再纸1，再纸2。
        """
        B = x.shape[0]
        all_tokens = []
        for i in range(3):
            # 取第 i 张纸: (B, 1, H, W)
            paper = x[:, i:i + 1, :, :]
            # 卷积投影: (B, embed_dim, H/16, W/16) = (B, 256, 16, 16)
            out = self.proj(paper)
            # 展平空间维度 → (B, embed_dim, num_patches) = (B, 256, 256)
            out = out.flatten(2)
            # 转置 → (B, num_patches, embed_dim) = (B, 256, 256)
            out = out.transpose(1, 2)
            all_tokens.append(out)
        # 拼接：纸0+纸1+纸2 → (B, 768, 256)
        tokens = torch.cat(all_tokens, dim=1)
        return tokens
