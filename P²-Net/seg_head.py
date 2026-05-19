"""Direct segmentation head — U-Net predicting multi-class defect mask from papers."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1), nn.GroupNorm(min(8, max(1, out_ch//8)), out_ch), nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1), nn.GroupNorm(min(8, max(1, out_ch//8)), out_ch), nn.GELU(),
        )
    def forward(self, x):
        return self.conv(x)


class UpBlock(nn.Module):
    """Bilinear upsample + 1x1 Conv instead of ConvTranspose — faster, no checkerboard."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.proj = nn.Conv2d(in_ch, out_ch, 1)  # channel reduction only
        self.conv = ConvBlock(out_ch * 2, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        x = self.proj(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class DirectSegHead(nn.Module):
    """U-Net: papers (B,3,H,W) -> multi-class logits (B,C,H,W).

    Supports 3 or 4 levels via num_levels parameter.
    Level 3: H/8 bottleneck (original). Level 4: H/16 bottleneck (deeper).
    """
    def __init__(self, in_ch=3, base_ch=16, out_ch=7, num_levels=3):
        super().__init__()
        c = base_ch
        self.num_levels = num_levels

        # Encoder
        self.enc1 = ConvBlock(in_ch, c)              # H
        self.pool1 = nn.Conv2d(c, c*2, 4, 2, 1)      # H/2
        self.enc2 = ConvBlock(c*2, c*2)
        self.pool2 = nn.Conv2d(c*2, c*4, 4, 2, 1)    # H/4
        self.enc3 = ConvBlock(c*4, c*4)
        self.pool3 = nn.Conv2d(c*4, c*8, 4, 2, 1)    # H/8

        if num_levels >= 4:
            self.enc4 = ConvBlock(c*8, c*8)
            self.pool4 = nn.Conv2d(c*8, c*16, 4, 2, 1)  # H/16
            self.bottleneck = ConvBlock(c*16, c*16)
        else:
            self.bottleneck = ConvBlock(c*8, c*8)

        # Decoder
        if num_levels >= 4:
            self.up4 = UpBlock(c*16, c*8)   # H/16 -> H/8
        self.up3 = UpBlock(c*8, c*4)        # H/8 -> H/4
        self.up2 = UpBlock(c*4, c*2)        # H/4 -> H/2
        self.up1 = UpBlock(c*2, c)          # H/2 -> H

        self.final = nn.Conv2d(c, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)                        # (B, c, H, W)
        e2 = self.enc2(self.pool1(e1))           # (B, c*2, H/2, W/2)
        e3 = self.enc3(self.pool2(e2))           # (B, c*4, H/4, W/4)

        if self.num_levels >= 4:
            e4 = self.enc4(self.pool3(e3))       # (B, c*8, H/8, W/8)
            b  = self.bottleneck(self.pool4(e4))  # (B, c*16, H/16, W/16)
            d4 = self.up4(b, e4)                  # (B, c*8, H/8, W/8)
            d3 = self.up3(d4, e3)                 # (B, c*4, H/4, W/4)
        else:
            b  = self.bottleneck(self.pool3(e3))  # (B, c*8, H/8, W/8)
            d3 = self.up3(b, e3)                  # (B, c*4, H/4, W/4)

        d2 = self.up2(d3, e2)                    # (B, c*2, H/2, W/2)
        d1 = self.up1(d2, e1)                    # (B, c, H, W)
        return self.final(d1)                    # (B, C, H, W)
