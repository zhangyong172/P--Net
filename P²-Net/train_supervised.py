"""P2-Net supervised training script for Mixed PCB dataset.

Ablation modes:
  full        Stage1→2→3→4→5→6→SegHead  (complete model)
  no_stage4   Stage1→2→3→5→6→SegHead    (skip cross-attention)
  no_cross    Stage1→2→3→Bridge→SegHead  (skip cross-attention + offset decoder)
"""
import torch
import torch.nn as nn
import torch.optim as optim
import sys, os, argparse
sys.path.insert(0, os.getcwd())

# Speed optimizations
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')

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
    """Full P2-Net model with ablation support."""
    def __init__(self, cfg, ablation='full'):
        super().__init__()
        self.ablation = ablation

        self.stage1 = Stage1_PaperGen(edge_weight=cfg.edge_weight, learnable=cfg.learnable_stage1)
        self.stage2 = Stage2_Encoding(img_size=cfg.image_size, patch_size=cfg.patch_size,
                                      embed_dim=cfg.dim)
        self.stage3 = Stage3_FrontTransformer(dim=cfg.dim, num_heads=cfg.num_heads,
                                              num_layers=cfg.front_layers)

        if ablation in ('full', 'no_stage4'):
            if ablation == 'full':
                self.stage4 = Stage4_CrossAttentionBottleneck(dim=cfg.dim, num_heads=cfg.num_heads,
                                                              window_size=cfg.window_size)
            self.stage5 = Stage5_RearTransformer(dim=cfg.dim, num_heads=cfg.num_heads,
                                                 num_layers=cfg.rear_layers)
            self.stage6 = Stage6_OffsetDecoder(embed_dim=cfg.dim, patch_size=cfg.patch_size, output_scale=cfg.offset_scale)
            self.stage7 = Stage7_AnomalyMap(sigma=cfg.sigma)
            # SegHead takes papers (3-channel) as input, outputs C classes
            self.seg_head = DirectSegHead(in_ch=3, base_ch=cfg.seg_base_ch, out_ch=cfg.num_classes)
        elif ablation == 'no_cross':
            self.bridge = TokenToImage(embed_dim=cfg.dim, img_size=cfg.image_size,
                                       patch_size=cfg.patch_size)
            # SegHead takes bridge-reconstructed image (3-channel) as input
            self.seg_head = DirectSegHead(in_ch=3, base_ch=cfg.seg_base_ch, out_ch=cfg.num_classes)

    def forward(self, x):
        papers = self.stage1(x)
        tokens = self.stage2(papers)
        tokens = self.stage3(tokens)

        if self.ablation == 'full':
            tokens = self.stage4(tokens)
            tokens = self.stage5(tokens)
            offset = self.stage6(tokens, papers)
            anomaly = self.stage7(papers, offset)
            seg_logits = self.seg_head(papers)
            return anomaly, offset, seg_logits

        elif self.ablation == 'no_stage4':
            tokens = self.stage5(tokens)
            offset = self.stage6(tokens, papers)
            anomaly = self.stage7(papers, offset)
            seg_logits = self.seg_head(papers)
            return anomaly, offset, seg_logits

        elif self.ablation == 'no_cross':
            img = self.bridge(tokens)
            seg_logits = self.seg_head(img)
            return None, None, seg_logits


def get_args():
    parser = argparse.ArgumentParser(description='P2-Net ablation study')
    parser.add_argument('--ablation', type=str, default='full',
                        choices=['full', 'no_stage4', 'no_cross',
                                 'no_mag', 'no_bg', 'no_smooth', 'no_seg',
                                 'bce_only', 'dice_only', 'fixed_paper'],
                        help='full|no_stage4|no_cross|no_mag|no_bg|no_smooth|no_seg|bce_only|dice_only|fixed_paper')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed (default: cfg.random_seed)')
    return parser.parse_args()


def train():
    args = get_args()
    ablation = args.ablation
    seed = args.seed if args.seed is not None else cfg.random_seed
    torch.manual_seed(seed)
    import numpy as np; np.random.seed(seed)
    import random; random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Ablation: {ablation}  Seed: {seed}")
    print(f"Device: {device}")

    # ── Data ──
    train_loader, val_loader, train_ds, val_ds = create_dataloaders(augment=cfg.augment)
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")
    print(f"Image size: {cfg.image_size}x{cfg.image_size}")
    print(f"Tokens per paper: {cfg.num_patches_per_paper}, Total tokens: {cfg.total_tokens}")

    # ── Model ──
    if ablation == 'fixed_paper':
        cfg.learnable_stage1 = False
        model = P2Net(cfg, ablation='full').to(device)
    elif ablation in ('no_mag', 'no_bg', 'no_smooth', 'no_seg', 'bce_only', 'dice_only'):
        model = P2Net(cfg, ablation='full').to(device)
    else:
        model = P2Net(cfg, ablation=ablation).to(device)
    model.train()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}  (trainable: {trainable_params:,})")

    # ── Optimizer ──
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    # ── Loss ──
    if ablation in ('full', 'no_stage4') or ablation in \
            ('no_mag', 'no_bg', 'no_smooth', 'no_seg', 'bce_only', 'dice_only', 'fixed_paper'):
        # Apply loss ablation overrides
        kw = dict(lambda_smooth=cfg.lambda_smooth, lambda_mag=cfg.lambda_mag,
                  lambda_seg=cfg.lambda_seg, lambda_seg_direct=cfg.lambda_seg_direct,
                  lambda_cap=cfg.lambda_cap, lambda_bg=cfg.lambda_bg,
                  mag_sat=cfg.mag_sat, cap_threshold=cfg.cap_threshold,
                  focal_gamma=cfg.focal_gamma)
        if ablation == 'no_mag':
            kw['lambda_mag'] = 0.0
        elif ablation == 'no_bg':
            kw['lambda_bg'] = 0.0
        elif ablation == 'no_smooth':
            kw['lambda_smooth'] = 0.0
        elif ablation == 'no_seg':
            kw['lambda_seg'] = 0.0
        elif ablation == 'bce_only':
            kw['binary_seg_mode'] = 'bce'
        elif ablation == 'dice_only':
            kw['binary_seg_mode'] = 'dice'

        criterion = TotalLoss(**kw)
        loss_name = "Focal" if cfg.focal_gamma > 0 else "CrossEntropy"
        print(f"Loss ({loss_name} gamma={cfg.focal_gamma}): smooth={kw['lambda_smooth']} mag={kw['lambda_mag']} "
              f"seg_anom={kw['lambda_seg']} seg_dir={kw['lambda_seg_direct']} "
              f"cap={kw['lambda_cap']} bg={kw['lambda_bg']} "
              f"bseg_mode={kw.get('binary_seg_mode', 'both')}")
    else:
        criterion = MultiClassSegLoss(focal_gamma=cfg.focal_gamma)
        loss_name = "Focal" if cfg.focal_gamma > 0 else "CrossEntropy"
        print(f"Loss: {loss_name} + multi-class Dice (direct only)")

    criterion = criterion.to(device)
    scaler = torch.amp.GradScaler('cuda')
    is_offset_model = ablation != 'no_cross'

    # ── Training loop ──
    print(f"\nStarting training: {cfg.epochs} epochs, batch_size={cfg.batch_size}\n")
    best_val = float('inf')

    for epoch in range(cfg.epochs):
        model.train()
        if is_offset_model:
            epoch_losses = {'total': 0.0, 'smooth': 0.0, 'magnitude': 0.0,
                            'background': 0.0, 'seg': 0.0, 'seg_direct': 0.0}
        else:
            epoch_losses = {'total': 0.0}

        for batch_idx, batch in enumerate(train_loader):
            images = batch['image'].to(device).float() / 127.5 - 1.0  # [0,255] -> [-1,1]
            mask_binary = batch['mask_binary'].to(device)
            class_mask = batch['class_mask'].to(device)

            with torch.amp.autocast('cuda'):
                anomaly, offset, seg_logits = model(images)

                if is_offset_model:
                    losses = criterion(offset, anomaly, seg_logits, mask_binary, class_mask)
                else:
                    seg_loss = criterion(seg_logits, class_mask)
                    losses = {'total': seg_loss}

            optimizer.zero_grad()
            scaler.scale(losses['total']).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            for k in epoch_losses:
                epoch_losses[k] += losses[k].item()

            if batch_idx % 20 == 0:
                line = f"Epoch {epoch+1:3d}/{cfg.epochs} Batch {batch_idx:3d}/{len(train_loader)} | total={losses['total'].item():.4f}"
                if is_offset_model:
                    line += f" dir={losses.get('seg_direct', losses['total']).item():.4f}" \
                            f" mag={losses['magnitude'].item():.4f}" \
                            f" bg={losses.get('background', 0).item():.4f}"
                print(line)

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

                if is_offset_model:
                    losses = criterion(offset, anomaly, seg_logits, mask_binary, class_mask)
                else:
                    seg_loss = criterion(seg_logits, class_mask)
                    losses = {'total': seg_loss}
                val_total += losses['total'].item()
        val_avg = val_total / max(len(val_loader), 1)

        print(f"\n=== Epoch {epoch+1}/{cfg.epochs} ===")
        print(f"  lr={scheduler.get_last_lr()[0]:.2e}")
        fmt = f"  train: total={epoch_losses['total']/n:.4f}"
        if is_offset_model:
            fmt += f"  dir={epoch_losses['seg_direct']/n:.4f}" \
                   f"  smooth={epoch_losses['smooth']/n:.4f}" \
                   f"  mag={epoch_losses['magnitude']/n:.4f}" \
                   f"  bg={epoch_losses['background']/n:.4f}"
        print(fmt)
        print(f"  val_loss={val_avg:.4f}")
        print()

        # Save best
        if val_avg < best_val:
            best_val = val_avg
            torch.save(model.state_dict(), f'weights/p2net_{ablation}_best.pt')
            print(f"  [Best model saved] val_loss={best_val:.4f}\n")

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, f'weights/checkpoint_{ablation}_epoch_{epoch+1}.pt')
            print(f"  [Checkpoint saved: checkpoint_{ablation}_epoch_{epoch+1}.pt]\n")

    # Final save
    torch.save(model.state_dict(), f'weights/p2net_{ablation}_final.pt')
    print(f"Final model saved: weights/p2net_{ablation}_final.pt  (best val_loss={best_val:.4f})")


if __name__ == '__main__':
    train()
