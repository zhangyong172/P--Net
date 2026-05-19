# Stage 2：特征编码器，将输入图像编码为特征表示
import torch
import torch.nn as nn

from patch_embed import PatchEmbed


class Stage2_Encoding(nn.Module):
    """P²-Net 阶段二：纸间编码。
    输入：三张纸 (B, 3, H, W)
    输出：token 序列 (B, 768, 256)
    步骤：
      1. Patch 划分与投影：16×16 滑窗，每张纸 → 256 个 256 维 token
      2. 注入空间位置编码（三张纸同一空间位置共享同一个 256 维 pos_embed）
      3. 注入纸索引编码（纸0/1/2 各一个全局 256 维 vec，初始为零）
      4. 序列化：拼接为 (B, 768, 256)
    """
    def __init__(self, img_size: int = 256, patch_size: int = 16, embed_dim: int = 256):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size)  # 每张纸的 patch 网格边长 = 16
        self.num_patches_per_paper = self.num_patches ** 2  # 每张纸 256 个 patch

        # Patch 投影（三纸共享权重）
        self.patch_embed = PatchEmbed(embed_dim=embed_dim, patch_size=patch_size)

        # 可学习的空间位置编码: (num_patches_per_paper, embed_dim) = (256, 256)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches_per_paper, embed_dim)
        )

        # 可学习的纸索引编码: (3, embed_dim) = (3, 256)，初始化为零
        self.paper_index_embed = nn.Parameter(
            torch.zeros(3, embed_dim)
        )

        # 初始化
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        # 纸索引编码保持零初始化（按论文设计）

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) 三张纸
        Returns:
            tokens: (B, 768, 256)
        """
        B = x.shape[0]

        # 第一步：Patch 投影 → (B, 768, 256)，顺序已是 [纸0_256, 纸1_256, 纸2_256]
        tokens = self.patch_embed(x)  # (B, 768, 256)

        # 第二步：注入空间位置编码
        # 三张纸在同一个空间位置的 token 共享同一个 pos_embed
        # pos_embed: (1, 256, 256) → 对三张纸重复 → (1, 768, 256)
        pos_embed_tiled = self.pos_embed.repeat(1, 3, 1)  # (1, 768, 256)
        tokens = tokens + pos_embed_tiled

        # 第三步：注入纸索引编码
        # paper_index_embed: (3, 256)
        # 纸0的所有256个token加第0个索引向量，纸1加第1个，纸2加第2个
        # 构造 (1, 768, 256) 的索引编码
        idx_embed = self.paper_index_embed.unsqueeze(0)  # (1, 3, 256)
        idx_embed = idx_embed.unsqueeze(2).expand(-1, -1, self.num_patches_per_paper, -1)
        # (1, 3, 256, 256) → (1, 768, 256)
        idx_embed = idx_embed.reshape(1, 3 * self.num_patches_per_paper, self.embed_dim)
        tokens = tokens + idx_embed

        # 第四步：序列化（已经在 patch_embed 中完成拼接，此处仅做维度确认）
        # 输出 (B, 768, 256)
        return tokens


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    import matplotlib.pyplot as plt
    import numpy as np

    print("\n" + "=" * 60)
    print("Stage2_Encoding 单元测试")
    print("=" * 60)

    batch_size = 2
    torch.manual_seed(42)
    papers = torch.randn(batch_size, 3, 256, 256) * 0.5
    print(f"输入 papers 形状: {papers.shape}")

    model = Stage2_Encoding(img_size=256, patch_size=16, embed_dim=256)
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    tokens = model(papers)
    print(f"输出 tokens 形状: {tokens.shape}")

    assert tokens.shape == (batch_size, 768, 256)
    print("形状验证通过: (2, 768, 256)")

    assert not torch.isnan(tokens).any()
    assert not torch.isinf(tokens).any()
    print("数值合法性验证通过: 无 NaN/Inf")

    print(f"均值: {tokens.mean().item():.6f}")
    print(f"标准差: {tokens.std(unbiased=False).item():.6f}")

    for i, name in enumerate(["Paper0", "Paper1", "Paper2"]):
        p = tokens[0, i*256:(i+1)*256, :]
        print(f"  {name}: mean={p.mean().item():.6f}, std={p.std(unbiased=False).item():.6f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i in range(3):
        p = tokens[0, i*256:(i+1)*256, :]
        energy = p.norm(dim=-1).reshape(16, 16).detach().numpy()
        im = axes[i].imshow(energy, cmap='viridis', aspect='equal')
        axes[i].set_title(f"Paper {i} (L2 norm, 16x16)")
        plt.colorbar(im, ax=axes[i])
    plt.suptitle("Stage2 Token Energy Heatmap")
    plt.tight_layout()
    plt.savefig("stage2_tokens_heatmap.png", dpi=150)
    print("热力图已保存: stage2_tokens_heatmap.png")

    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
    for i in range(3):
        p = tokens[0, i*256:(i+1)*256, :]
        rgb = p[:, :3].detach()
        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
        rgb_img = rgb.reshape(16, 16, 3).numpy()
        axes2[i].imshow(rgb_img)
        axes2[i].set_title(f"Paper {i} (Pseudo-RGB)")
        axes2[i].axis('off')
    plt.suptitle("Stage2 Feature Pseudo-RGB")
    plt.tight_layout()
    plt.savefig("stage2_tokens_rgb.png", dpi=150)
    print("伪彩色图已保存: stage2_tokens_rgb.png")

    print("\n" + "=" * 60)
    print("Stage2_Encoding 测试全部通过！")
    print("=" * 60)
