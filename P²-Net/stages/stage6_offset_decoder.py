# Stage 6：偏移场解码器 — token + paper skip connections → offset field
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F


class PaperEncoder(nn.Module):
    """Encode a single paper into multi-scale features for skip connections.

    Number of downsample levels = log2(patch_size), so coarsest feature
    always matches the token grid resolution (H/patch_size).

    Input:  (B, 1, H, W)
    Output: list of features [f1, f2, ..., fN] at H/2, H/4, ..., H/patch_size
    """
    def __init__(self, patch_size: int = 16):
        super().__init__()
        num_downs = int(math.log2(patch_size))  # 4 for p16, 5 for p32
        self.num_downs = num_downs

        # Channel schedule per down level
        if num_downs == 4:
            down_chs = [32, 64, 128, 128]
        elif num_downs == 5:
            down_chs = [32, 64, 128, 256, 256]
        else:
            raise ValueError(f"Unsupported patch_size={patch_size} (num_downs={num_downs})")

        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1), nn.GELU())

        in_ch = 16
        self.downs = nn.ModuleList()
        for ch in down_chs:
            self.downs.append(nn.Sequential(
                nn.Conv2d(in_ch, ch, 4, 2, 1), nn.GELU()))
            in_ch = ch

    def forward(self, x):
        f0 = self.stem(x)
        features = []
        feat = f0
        for down in self.downs:
            feat = down(feat)
            features.append(feat)
        return features  # [H/2, H/4, ..., H/patch_size]


class TokenDecoder(nn.Module):
    """Single-paper decoder with skip connections from PaperEncoder.

    Skip chain: coarsest(H/patch_size) → ... → H/2 → H.
    """
    def __init__(self, embed_dim=256, patch_size=16, output_scale=5.0):
        super().__init__()
        num_downs = int(math.log2(patch_size))
        self.num_downs = num_downs
        self.output_scale = nn.Parameter(torch.tensor(float(output_scale)))

        # hidden_dims: channels after each upsample block (one per down level)
        if num_downs == 4:
            hidden_dims = [128, 64, 32, 16]
            # paper channels from coarsest to finest (reverse of down_chs)
            skip_chs = [128, 128, 64, 32]
        elif num_downs == 5:
            hidden_dims = [128, 64, 32, 16, 8]
            skip_chs = [256, 256, 128, 64, 32]
        else:
            raise ValueError(f"Unsupported patch_size={patch_size}")

        # First merge: tokens + coarsest skip
        # Then one merge per upsample block
        merge_in_chs = [embed_dim + skip_chs[0]]
        for i in range(len(hidden_dims) - 1):
            merge_in_chs.append(hidden_dims[i] + skip_chs[i + 1])
        merge_out_chs = [embed_dim] + hidden_dims[:-1]

        self.merge_convs = nn.ModuleList()
        self.merge_norms = nn.ModuleList()
        for in_c, out_c in zip(merge_in_chs, merge_out_chs):
            self.merge_convs.append(nn.Conv2d(in_c, out_c, 1))
            self.merge_norms.append(nn.GroupNorm(min(8, out_c), out_c))

        self.up_blocks = nn.ModuleList()
        in_ch = embed_dim
        for hd in hidden_dims:
            self.up_blocks.append(nn.Sequential(
                nn.ConvTranspose2d(in_ch, hd, kernel_size=4, stride=2, padding=1),
                nn.GELU(),
            ))
            in_ch = hd

        self.final_conv = nn.Conv2d(hidden_dims[-1], 2, kernel_size=1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.final_conv.weight, mean=0.0, std=0.3)
        nn.init.zeros_(self.final_conv.bias)

    def forward(self, tokens, skips):
        # tokens: (B, N, D) — per-paper tokens
        # skips:  [f1, f2, ..., fN] — paper features fine→coarse (H/2 → H/patch_size)
        B, N, D = tokens.shape
        Hp = Wp = int(N ** 0.5)

        # Reshape tokens to spatial grid, merge with coarsest skip (last element)
        x = tokens.transpose(1, 2).reshape(B, D, Hp, Wp)
        x = torch.cat([x, skips[-1]], dim=1)
        x = self.merge_convs[0](x)
        x = self.merge_norms[0](x)
        x = F.gelu(x)

        # Progressive upsample, merging finer skips from coarse to fine
        skip_list = list(reversed(skips[:-1]))  # second-coarsest → finest
        for i, up in enumerate(self.up_blocks):
            x = up(x)
            if i < len(skip_list):
                x = torch.cat([x, skip_list[i]], dim=1)
                x = self.merge_convs[i + 1](x)
                x = self.merge_norms[i + 1](x)
                x = F.gelu(x)

        x = self.final_conv(x)          # (B, 2, H, W)
        return torch.tanh(x) * self.output_scale


class Stage6_OffsetDecoder(nn.Module):
    """P2-Net Stage 6: offset decoder with paper skip connections.

    Input:  tokens (B, 3*Npp, D) from Stage5
            papers (B, 3, H, W)  from Stage1
    Output: offset field (B, 3, 2, H, W)
    """
    def __init__(self, embed_dim=256, patch_size=16, output_scale=20.0, **kwargs):
        super().__init__()
        self.paper_encoder = PaperEncoder(patch_size=patch_size)
        self.decoder = TokenDecoder(embed_dim=embed_dim, patch_size=patch_size,
                                    output_scale=output_scale, **kwargs)

    def forward(self, tokens, papers):
        B, N, D = tokens.shape
        _, _, H, W = papers.shape
        Npp = N // 3
        papers_flat = papers.unsqueeze(2).reshape(B * 3, 1, H, W)
        skips = self.paper_encoder(papers_flat)
        tokens_flat = tokens.reshape(B * 3, Npp, D)
        off = self.decoder(tokens_flat, skips)
        return off.reshape(B, 3, 2, H, W)
