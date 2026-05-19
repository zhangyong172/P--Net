"""P2-Net training on DeepPCB dataset.

Trains P2-Net with multi-class segmentation + offset/anomaly path.
Supports ablation modes and cross-defect holdout.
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
from seg_head import DirectSegHead
from dataset_deeppcb import DeepPCBDataset, create_deeppcb_split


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
            self.seg_head = DirectSegHead(in_ch=3, base_ch=cfg.seg_base_ch, out_ch=cfg.num_classes)
        elif ablation == 'no_cross':
            self.bridge = TokenToImage(embed_dim=cfg.dim, img_size=cfg.image_size,
                                       patch_size=cfg.patch_size)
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
    parser = argparse.ArgumentParser(description='P2-Net DeepPCB training')
    parser.add_argument('--ablation', type=str, default='full',
                        choices=['full', 'no_stage4', 'no_cross'])
    parser.add_argument('--holdout', type=int, default=-1,
                        choices=[-1, 1, 2, 3, 4, 5, 6],
                        help='Defect class to hold out (1..6); -1 = train on all')
    parser.add_argument('--data_root', type=str,
                        default=r'D:\DeepPCB-master\DeepPCB-master\PCBData')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    return parser.parse_args()


def train():
    args = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Override config from CLI
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr

    data_root = args.data_root
    holdout = args.holdout
    holdout_name = cfg.class_names[holdout] if holdout > 0 else 'none'

    print(f"DeepPCB Training: ablation={args.ablation}, holdout={holdout} ({holdout_name})")
    print(f"Data root: {data_root}")
    print(f"Device: {device}")

    # ── Data ──
    train_loader, val_loader, test_loader, train_ds, val_ds, test_ds, train_grp, val_grp, test_grp = \
        create_deeppcb_split(data_root=data_root, target_size=cfg.image_size,
                            batch_size=cfg.batch_size)
    print(f"Train groups: {train_grp}")
    print(f"Val groups:   {val_grp}")
    print(f"Test groups:  {test_grp}")
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}")

    # ── Model ──
    model = P2Net(cfg, ablation=args.ablation).to(device)
    model.train()
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")

    # ── Optimizer ──
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    # ── Loss ──
    if args.ablation in ('full', 'no_stage4'):
        criterion = TotalLoss(lambda_smooth=cfg.lambda_smooth, lambda_mag=cfg.lambda_mag,
                              lambda_seg=cfg.lambda_seg, lambda_seg_direct=cfg.lambda_seg_direct,
                              lambda_cap=cfg.lambda_cap, mag_sat=cfg.mag_sat,
                              cap_threshold=cfg.cap_threshold,
                              focal_gamma=cfg.focal_gamma)
    else:
        criterion = MultiClassSegLoss(focal_gamma=cfg.focal_gamma)
    criterion = criterion.to(device)
    scaler = torch.amp.GradScaler('cuda')

    # ── Checkpoint naming ──
    if holdout > 0:
        tag = f'deeppcb_holdout{holdout}_{args.ablation}'
    else:
        tag = f'deeppcb_{args.ablation}'

    # ── Training loop ──
    best_val = float('inf')
    for epoch in range(cfg.epochs):
        model.train()
        epoch_losses = {'total': 0.0, 'smooth': 0.0, 'magnitude': 0.0,
                        'seg': 0.0, 'seg_direct': 0.0}

        for batch_idx, batch in enumerate(train_loader):
            images = batch['image'].to(device).float() / 127.5 - 1.0
            mask_binary = batch['mask_binary'].to(device)
            class_mask = batch['class_mask'].to(device)

            # If holdout, mask the held-out class as background (cross-defect setup)
            if holdout > 0:
                class_mask[class_mask == holdout] = 0
                mask_binary = (class_mask > 0).float().unsqueeze(1).repeat(1, 3, 1, 1)

            with torch.amp.autocast('cuda'):
                anomaly, offset, seg_logits = model(images)
                if args.ablation in ('full', 'no_stage4'):
                    losses = criterion(offset, anomaly, seg_logits, mask_binary, class_mask)
                else:
                    losses = {'total': criterion(seg_logits, class_mask)}

            optimizer.zero_grad()
            scaler.scale(losses['total']).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            for k in epoch_losses:
                if k in losses:
                    epoch_losses[k] += losses[k].item()

            if batch_idx % 20 == 0:
                info = f"Epoch {epoch+1:3d}/{cfg.epochs} Batch {batch_idx:3d}/{len(train_loader)} | total={losses['total'].item():.4f}"
                if args.ablation in ('full', 'no_stage4'):
                    info += f" dir={losses.get('seg_direct', 0):.4f} mag={losses.get('magnitude', 0):.4f}"
                print(info)

        scheduler.step()
        n = max(len(train_loader), 1)

        # ── Validation ──
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device).float() / 127.5 - 1.0
                mask_binary = batch['mask_binary'].to(device)
                class_mask = batch['class_mask'].to(device)
                anomaly, offset, seg_logits = model(images)
                if args.ablation in ('full', 'no_stage4'):
                    losses = criterion(offset, anomaly, seg_logits, mask_binary, class_mask)
                else:
                    losses = {'total': criterion(seg_logits, class_mask)}
                val_total += losses['total'].item()
        val_avg = val_total / max(len(val_loader), 1)

        print(f"\n=== Epoch {epoch+1}/{cfg.epochs} lr={scheduler.get_last_lr()[0]:.2e} ===")
        train_info = f"  train: total={epoch_losses['total']/n:.4f}"
        if args.ablation in ('full', 'no_stage4'):
            train_info += f"  dir={epoch_losses['seg_direct']/n:.4f}"
            train_info += f"  mag={epoch_losses['magnitude']/n:.4f}"
        print(train_info)
        print(f"  val_loss={val_avg:.4f}")

        if val_avg < best_val:
            best_val = val_avg
            torch.save(model.state_dict(), f'{tag}_best.pt')
            print(f"  [Best saved]")

        if (epoch + 1) % 30 == 0:
            torch.save(model.state_dict(), f'{tag}_ep{epoch+1}.pt')

        print()

    torch.save(model.state_dict(), f'{tag}_final.pt')
    print(f"Final saved. Best val_loss={best_val:.4f}")


if __name__ == '__main__':
    train()
