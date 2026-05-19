"""P²-Net unsupervised training on MVTec AD carpet — normal samples only.
Aligns with PaDiM/PatchCore protocol: train on normal, evaluate anomaly AUROC.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import sys, os, argparse
import numpy as np
from glob import glob
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms as T

sys.path.insert(0, os.getcwd())
from config import cfg
from stages.stage1_paper_gen import Stage1_PaperGen
from stages.stage2_encoding import Stage2_Encoding
from stages.stage3_front_transformer import Stage3_FrontTransformer
from stages.stage4_cross_attention import Stage4_CrossAttentionBottleneck
from stages.stage5_rear_transformer import Stage5_RearTransformer
from stages.stage6_offset_decoder import Stage6_OffsetDecoder
from stages.stage7_anomaly_map import Stage7_AnomalyMap
from losses import SmoothnessLoss, BackgroundOffsetLoss


class MVTecNormalDataset(Dataset):
    """Only good/normal images — no defect masks."""
    def __init__(self, root, split='train', img_size=320):
        good_imgs = sorted(glob(f'{root}/train/good/*.png'))
        test_good = sorted(glob(f'{root}/test/good/*.png'))

        if split == 'train':
            self.images = good_imgs
        elif split == 'val':
            self.images = test_good[:14]
        else:
            self.images = test_good

        self.transform = T.Compose([
            T.Resize(img_size),
            T.CenterCrop(img_size),
            T.ToTensor(),
        ])

        print(f"MVTec carpet unsupervised {split}: {len(self.images)} normal images")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        return self.transform(img)


class P2NetUnsup(nn.Module):
    """P²-Net for unsupervised anomaly detection — no SegHead."""
    def __init__(self, cfg):
        super().__init__()
        self.stage1 = Stage1_PaperGen(edge_weight=cfg.edge_weight, learnable=cfg.learnable_stage1)
        self.stage2 = Stage2_Encoding(img_size=cfg.image_size, patch_size=cfg.patch_size, embed_dim=cfg.dim)
        self.stage3 = Stage3_FrontTransformer(dim=cfg.dim, num_heads=cfg.num_heads, num_layers=cfg.front_layers)
        self.stage4 = Stage4_CrossAttentionBottleneck(dim=cfg.dim, num_heads=cfg.num_heads, window_size=cfg.window_size)
        self.stage5 = Stage5_RearTransformer(dim=cfg.dim, num_heads=cfg.num_heads, num_layers=cfg.rear_layers)
        self.stage6 = Stage6_OffsetDecoder(embed_dim=cfg.dim, patch_size=cfg.patch_size, output_scale=cfg.offset_scale)
        self.stage7 = Stage7_AnomalyMap(sigma=cfg.sigma)

    def forward(self, x):
        papers = self.stage1(x)
        tokens = self.stage2(papers)
        tokens = self.stage3(tokens)
        tokens = self.stage4(tokens)
        tokens = self.stage5(tokens)
        offset = self.stage6(tokens, papers)
        anomaly = self.stage7(papers, offset)
        return anomaly, offset


class UnsupLoss(nn.Module):
    """Unsupervised loss: smoothness + background (all-region) + cap.
    mask=0 everywhere → treat entire image as background."""
    def __init__(self, lambda_smooth=1.0, lambda_bg=1.0, lambda_cap=0.05, cap_threshold=12.0):
        super().__init__()
        self.smooth_loss = SmoothnessLoss()
        self.bg_loss = BackgroundOffsetLoss()
        self.lambda_smooth = lambda_smooth
        self.lambda_bg = lambda_bg
        self.lambda_cap = lambda_cap
        self.cap_threshold = cap_threshold

    def forward(self, offset: torch.Tensor) -> dict:
        B, C, _, H, W = offset.shape
        mask_zeros = torch.zeros(B, C, H, W, device=offset.device)

        L_smooth = self.smooth_loss(offset, mask_zeros)
        L_bg = self.bg_loss(offset, mask_zeros)

        offset_sq = offset[:, :, 0:1] ** 2 + offset[:, :, 1:2] ** 2
        offset_mag = torch.sqrt(offset_sq + 1e-6)
        L_cap = F.relu(offset_mag - self.cap_threshold).mean()

        total = (self.lambda_smooth * L_smooth +
                 self.lambda_bg * L_bg +
                 self.lambda_cap * L_cap)

        return {
            'total': total,
            'smooth': L_smooth,
            'background': L_bg,
            'cap': L_cap,
            'offset_mean': offset_mag.mean(),
        }


def train(root, epochs=100, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed = cfg.random_seed
    torch.manual_seed(seed); np.random.seed(seed)
    import random; random.seed(seed)

    train_ds = MVTecNormalDataset(root, 'train', cfg.image_size)
    val_ds = MVTecNormalDataset(root, 'val', cfg.image_size)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                               num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                             num_workers=4, pin_memory=True)

    model = P2NetUnsup(cfg).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device}  Params: {params:,}  LR: {lr}")

    criterion = UnsupLoss(lambda_smooth=1.0, lambda_bg=1.0, lambda_cap=0.1,
                          cap_threshold=cfg.cap_threshold).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda')

    best_val = float('inf')

    for epoch in range(epochs):
        model.train()
        epoch_parts = {'total': 0, 'smooth': 0, 'background': 0, 'cap': 0, 'offset_mean': 0}

        for batch_idx, images in enumerate(train_loader):
            images = images.to(device) * 2 - 1

            with torch.amp.autocast('cuda'):
                anomaly, offset = model(images)
                losses = criterion(offset)

            optimizer.zero_grad()
            scaler.scale(losses['total']).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            for k in epoch_parts:
                epoch_parts[k] += losses[k].item()

            if batch_idx % 10 == 0:
                print(f"E {epoch+1:3d}/{epochs} B {batch_idx:3d}/{len(train_loader)} | "
                      f"total={losses['total'].item():.4f} sm={losses['smooth'].item():.4f} "
                      f"bg={losses['background'].item():.4f} |off|={losses['offset_mean'].item():.4f}")

        scheduler.step()
        n = len(train_loader)

        # Validation — check anomaly map on unseen normal images
        model.eval()
        val_anom_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for images in val_loader:
                images = images.to(device) * 2 - 1
                anomaly, offset = model(images)
                val_anom_sum += anomaly.mean().item() * images.size(0)
                val_count += images.size(0)
        val_avg = val_anom_sum / max(val_count, 1)

        print(f"=== Epoch {epoch+1}/{epochs} | "
              f"sm={epoch_parts['smooth']/n:.4f} bg={epoch_parts['background']/n:.4f} "
              f"cap={epoch_parts['cap']/n:.4f} |off|={epoch_parts['offset_mean']/n:.4f} "
              f"| val_anom={val_avg:.6f} ===\n")

        if val_avg < best_val:
            best_val = val_avg
            torch.save(model.state_dict(), 'p2net_mvtec_unsup_best.pt')
            print(f"  [Best] val_anom={best_val:.6f}\n")

        if (epoch + 1) % 20 == 0:
            torch.save(model.state_dict(), f'p2net_mvtec_unsup_ep{epoch+1}.pt')

    torch.save(model.state_dict(), 'p2net_mvtec_unsup_final.pt')
    print(f"Done. Best val_anom={best_val:.6f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default=r'D:\mvtec_detection\carpet')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    train(args.root, args.epochs, args.lr)
