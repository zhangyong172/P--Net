"""P2-Net cross-defect generalisation training.

Trains the full model with one defect class held out (masked as background).
Tests whether the offset/anomaly path can detect the unseen defect type.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import sys, os, argparse
sys.path.insert(0, os.getcwd())

from config import cfg
from stages.stage1_paper_gen import Stage1_PaperGen
from stages.stage2_encoding import Stage2_Encoding
from stages.stage3_front_transformer import Stage3_FrontTransformer
from stages.stage4_cross_attention import Stage4_CrossAttentionBottleneck
from stages.stage5_rear_transformer import Stage5_RearTransformer
from stages.stage6_offset_decoder import Stage6_OffsetDecoder
from stages.stage7_anomaly_map import Stage7_AnomalyMap
from stages.token_to_image import TokenToImage
from losses import TotalLoss, MultiClassSegLoss
from data_loader import create_dataloaders
from seg_head import DirectSegHead


class P2Net(nn.Module):
    """Full P2-Net model — unchanged from train_supervised.py."""
    def __init__(self, cfg, ablation='full'):
        super().__init__()
        self.ablation = ablation
        self.stage1 = Stage1_PaperGen(edge_weight=cfg.edge_weight, learnable=cfg.learnable_stage1)
        self.stage2 = Stage2_Encoding(img_size=cfg.image_size, patch_size=cfg.patch_size,
                                      embed_dim=cfg.dim)
        self.stage3 = Stage3_FrontTransformer(dim=cfg.dim, num_heads=cfg.num_heads,
                                              num_layers=cfg.front_layers)
        if ablation == 'full':
            self.stage4 = Stage4_CrossAttentionBottleneck(dim=cfg.dim, num_heads=cfg.num_heads,
                                                          window_size=cfg.window_size)
        self.stage5 = Stage5_RearTransformer(dim=cfg.dim, num_heads=cfg.num_heads,
                                             num_layers=cfg.rear_layers)
        self.stage6 = Stage6_OffsetDecoder(embed_dim=cfg.dim, patch_size=cfg.patch_size, output_scale=cfg.offset_scale)
        self.stage7 = Stage7_AnomalyMap(sigma=cfg.sigma)
        self.seg_head = DirectSegHead(in_ch=3, base_ch=cfg.seg_base_ch, out_ch=cfg.num_classes)

    def forward(self, x):
        papers = self.stage1(x)
        tokens = self.stage2(papers)
        tokens = self.stage3(tokens)
        tokens = self.stage4(tokens)
        tokens = self.stage5(tokens)
        offset = self.stage6(tokens, papers)
        anomaly = self.stage7(papers, offset)
        seg_logits = self.seg_head(papers)
        return anomaly, offset, seg_logits


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', type=int, default=6,
                        choices=[1, 2, 3, 4, 5, 6],
                        help='Defect class ID to hold out (1..6), default=6 (spurious_copper)')
    return parser.parse_args()


def train():
    args = get_args()
    holdout = args.holdout
    holdout_name = cfg.class_names[holdout]
    torch.manual_seed(cfg.random_seed)
    import numpy as np; np.random.seed(cfg.random_seed)
    import random; random.seed(cfg.random_seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Cross-Defect Generalisation: hold out class {holdout} ({holdout_name})")
    print(f"Device: {device}")

    # ── Data (training masks exclude held-out class) ──
    train_loader, val_loader, train_ds, val_ds = create_dataloaders(
        augment=cfg.augment, holdout_class=holdout)
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")
    print(f"Note: training masks treat class {holdout} as background")

    # ── Model ──
    model = P2Net(cfg).to(device)
    model.train()
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")

    # ── Optimizer ──
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    # ── Loss ──
    criterion = TotalLoss(lambda_smooth=cfg.lambda_smooth, lambda_mag=cfg.lambda_mag,
                          lambda_seg=cfg.lambda_seg, lambda_seg_direct=cfg.lambda_seg_direct,
                          lambda_cap=cfg.lambda_cap, lambda_bg=cfg.lambda_bg,
                          mag_sat=cfg.mag_sat,
                          cap_threshold=cfg.cap_threshold)
    criterion = criterion.to(device)
    scaler = torch.amp.GradScaler('cuda')

    # ── Training ──
    best_val = float('inf')
    for epoch in range(cfg.epochs):
        model.train()
        epoch_losses = {'total': 0.0, 'smooth': 0.0, 'magnitude': 0.0,
                        'background': 0.0, 'seg': 0.0, 'seg_direct': 0.0}

        for batch_idx, batch in enumerate(train_loader):
            images = batch['image'].to(device).float() / 127.5 - 1.0
            mask_binary = batch['mask_binary'].to(device)
            class_mask = batch['class_mask'].to(device)

            with torch.amp.autocast('cuda'):
                anomaly, offset, seg_logits = model(images)
                losses = criterion(offset, anomaly, seg_logits, mask_binary, class_mask)

            optimizer.zero_grad()
            scaler.scale(losses['total']).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            for k in epoch_losses:
                epoch_losses[k] += losses[k].item()

            if batch_idx % 20 == 0:
                print(f"Epoch {epoch+1:3d}/{cfg.epochs} Batch {batch_idx:3d}/{len(train_loader)} | "
                      f"total={losses['total'].item():.4f} dir={losses['seg_direct'].item():.4f} "
                      f"mag={losses['magnitude'].item():.4f} "
                      f"bg={losses.get('background', 0).item():.4f}")

        scheduler.step()
        n = len(train_loader)

        # ── Validation ──
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device).float() / 127.5 - 1.0
                mask_binary = batch['mask_binary'].to(device)
                class_mask = batch['class_mask'].to(device)
                anomaly, offset, seg_logits = model(images)
                losses = criterion(offset, anomaly, seg_logits, mask_binary, class_mask)
                val_total += losses['total'].item()
        val_avg = val_total / max(len(val_loader), 1)

        print(f"\n=== Epoch {epoch+1}/{cfg.epochs} lr={scheduler.get_last_lr()[0]:.2e} ===")
        print(f"  train: total={epoch_losses['total']/n:.4f}  "
              f"dir={epoch_losses['seg_direct']/n:.4f}  "
              f"bg={epoch_losses['background']/n:.4f}")
        print(f"  val_loss={val_avg:.4f}")

        if val_avg < best_val:
            best_val = val_avg
            torch.save(model.state_dict(), f'p2net_holdout{holdout}_best.pt')
            print(f"  [Best saved]")

        if (epoch + 1) % 20 == 0:
            torch.save(model.state_dict(), f'p2net_holdout{holdout}_ep{epoch+1}.pt')

        print()

    torch.save(model.state_dict(), f'p2net_holdout{holdout}_final.pt')
    print(f"Final saved. Best val_loss={best_val:.4f}")


if __name__ == '__main__':
    train()
