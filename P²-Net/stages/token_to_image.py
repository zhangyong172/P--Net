"""TokenToImage bridge: converts Stage3 tokens back to a 3-channel image for SegHead.

Used by the no_cross ablation, which skips Stages 4/5/6 (cross-attention, rear transformer, offset decoder).
Each paper's tokens (B, Npp, D) are reshaped to (B, D, Hp, Wp) and upsampled to (B, 1, H, W).
The 3 outputs are concatenated to form (B, 3, H, W) — same shape as the original papers.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PaperTokenDecoder(nn.Module):
    """Decode one paper's tokens (B, Npp, D) → (B, 1, H, W) via learned upsampling.

    Npp = (image_size // patch_size) ** 2  → 400 for 320/16
    Upsample chain built dynamically: num_ups = log2(patch_size)
      320/p16 (4 ups): 20×20 → 40→80→160→320
      640/p32 (5 ups): 20×20 → 40→80→160→320→640
    """
    def __init__(self, embed_dim=256, img_size=320, patch_size=16):
        super().__init__()
        self.grid = img_size // patch_size

        num_ups = int(math.log2(patch_size))
        if num_ups < 1:
            raise ValueError(f"patch_size={patch_size} too small, need >= 2")

        # Build dynamic upsample chain
        ch = embed_dim
        self.ups = nn.ModuleList()
        for i in range(num_ups):
            out_ch = max(8, ch // 2)
            self.ups.append(nn.Sequential(
                nn.ConvTranspose2d(ch, out_ch, 4, 2, 1), nn.GELU()))
            ch = out_ch
        self.final = nn.Conv2d(ch, 1, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        B, N, D = x.shape
        Hp = Wp = self.grid
        x = x.transpose(1, 2).reshape(B, D, Hp, Wp)
        for up in self.ups:
            x = up(x)
        return self.final(x)


class TokenToImage(nn.Module):
    """Convert Stage3 tokens (B, 3*Npp, D) → image (B, 3, H, W) for SegHead."""
    def __init__(self, embed_dim=256, img_size=320, patch_size=16):
        super().__init__()
        self.decoder = PaperTokenDecoder(embed_dim, img_size, patch_size)

    def forward(self, tokens):
        B, N, D = tokens.shape
        Npp = N // 3
        # Fuse 3-paper batch dim
        tokens_flat = tokens.reshape(B * 3, Npp, D)
        out = self.decoder(tokens_flat)  # (B*3, 1, H, W)
        return out.reshape(B, 3, *out.shape[-2:])
