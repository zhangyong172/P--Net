"""Stage 1: Paper generation — learnable CNN stem or fixed Scharr operator."""
import torch
import torch.nn as nn

from ops.scharr import ScharrOperator
from ops.instance_norm import InstanceNormStdOnly


class LearnablePaperStem(nn.Module):
    """Small CNN that learns to generate defect-sensitive papers from RGB.

    Replaces the fixed inter-channel difference + Scharr edge operator
    with a lightweight learnable stem (~9K params).
    """
    def __init__(self, in_ch=3, out_ch=3, mid_ch=32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, 1, 1), nn.GELU(),
            nn.Conv2d(mid_ch, mid_ch, 3, 1, 1), nn.GELU(),
            nn.Conv2d(mid_ch, out_ch, 3, 1, 1),
        )

    def forward(self, x):
        return self.stem(x)


class Stage1_PaperGen(nn.Module):
    """P2-Net Stage 1: Paper generation.

    Two modes:
      - learnable=True:  A small CNN stem learns to extract 3 defect-sensitive
                          "paper" channels from raw RGB. (~9K params)
      - learnable=False: Original fixed inter-channel difference + Scharr edges.
                          (zero parameters)

    Input:  RGB image (B,3,H,W) normalized to [-1,1]
    Output: 3 papers (B,3,H,W) instance-normalized to ~[-3,3]
    """
    def __init__(self, edge_weight: float = 0.3, eps: float = 1e-6, learnable: bool = True):
        super().__init__()
        self.learnable = learnable
        self.edge_weight = edge_weight
        self.eps = eps

        if learnable:
            self.stem = LearnablePaperStem(in_ch=3, out_ch=3, mid_ch=32)
        else:
            self.scharr = ScharrOperator()
        self.inst_norm = InstanceNormStdOnly(eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.learnable:
            papers = self.stem(x)
        else:
            r = x[:, 0:1, :, :]
            g = x[:, 1:2, :, :]
            b = x[:, 2:3, :, :]

            is_gray = ((r - g).abs().max() < 1e-3 and (g - b).abs().max() < 1e-3)

            if is_gray:
                gray = r
                edge_mag = self.scharr(gray.repeat(1, 3, 1, 1))[:, 0:1, :, :]
                gray_enhanced = gray + self.edge_weight * edge_mag
                paper0 = gray_enhanced
                paper1 = self.scharr.dx(gray)
                paper2 = self.scharr.dy(gray)
                papers = torch.cat([paper0, paper1, paper2], dim=1)
            else:
                paper0 = r - g
                paper1 = g - b
                paper2 = b - r
                papers = torch.cat([paper0, paper1, paper2], dim=1)
                grad_mag = self.scharr(papers)
                papers = papers + self.edge_weight * grad_mag

        papers = self.inst_norm(papers)
        return papers
