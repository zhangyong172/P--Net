"""P2-Net supervised training on MVTec AD carpet (cross-domain proof).
RGB texture domain, pixel-level defect masks, 5 defect types.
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
from losses import TotalLoss
from seg_head import DirectSegHead


class MVTecCarpetDataset(Dataset):
    """MVTec AD carpet: RGB texture with 5 defect types + good samples.
    Train: all good + 80% of each defect type with masks.
    Val: 20% of each defect type + some good.
    """
    def __init__(self, root, split='train', img_size=320):
        self.root = root
        self.img_size = img_size

        good_imgs = sorted(glob(f'{root}/train/good/*.png'))
        test_good = sorted(glob(f'{root}/test/good/*.png'))

        # Collect defect images with masks
        defect_imgs, defect_masks = [], []
        test_dir = f'{root}/test'
        gt_dir = f'{root}/ground_truth'
        for cls in sorted(os.listdir(test_dir)):
            if cls == 'good':
                continue
            cls_imgs = sorted(glob(f'{test_dir}/{cls}/*.png'))
            cls_gts = sorted(glob(f'{gt_dir}/{cls}/*.png'))
            if not cls_gts:
                cls_gts = sorted(glob(f'{gt_dir}/{cls}/*_mask.png'))
            for img, gt in zip(cls_imgs, cls_gts):
                defect_imgs.append(img)
                defect_masks.append(gt)

        # Shuffle with fixed seed for reproducibility
        rng = np.random.RandomState(42)
        idx = rng.permutation(len(defect_imgs))
        defect_imgs = [defect_imgs[i] for i in idx]
        defect_masks = [defect_masks[i] for i in idx]

        n_train = int(len(defect_imgs) * 0.8)

        if split == 'train':
            self.images = good_imgs + defect_imgs[:n_train]
            self.masks = [None] * len(good_imgs) + defect_masks[:n_train]
        else:
            self.images = test_good[:14] + defect_imgs[n_train:]
            self.masks = [None] * 14 + defect_masks[n_train:]

        # Resize keeping aspect ratio, then center crop
        self.transform = T.Compose([
            T.Resize(img_size),
            T.CenterCrop(img_size),
            T.ToTensor(),
        ])

        n_defect = sum(1 for m in self.masks if m is not None)
        print(f"MVTec carpet {split}: {len(self.images)} images ({n_defect} with defects)")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        img_tensor = self.transform(img)

        mask_path = self.masks[idx]
        if mask_path is not None:
            mask = Image.open(mask_path).convert('L')
            mask = T.Resize(self.img_size)(mask)
            mask = T.CenterCrop(self.img_size)(mask)
            mask = T.ToTensor()(mask).squeeze(0)
            mask_bin = (mask > 0.1).float()
        else:
            mask_bin = torch.zeros(self.img_size, self.img_size)

        return img_tensor, mask_bin


class P2NetMVTec(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.stage1 = Stage1_PaperGen(edge_weight=cfg.edge_weight, learnable=cfg.learnable_stage1)
        self.stage2 = Stage2_Encoding(img_size=cfg.image_size, patch_size=cfg.patch_size,
                                      embed_dim=cfg.dim)
        self.stage3 = Stage3_FrontTransformer(dim=cfg.dim, num_heads=cfg.num_heads,
                                              num_layers=cfg.front_layers)
        self.stage4 = Stage4_CrossAttentionBottleneck(dim=cfg.dim, num_heads=cfg.num_heads,
                                                      window_size=cfg.window_size)
        self.stage5 = Stage5_RearTransformer(dim=cfg.dim, num_heads=cfg.num_heads,
                                             num_layers=cfg.rear_layers)
        self.stage6 = Stage6_OffsetDecoder(embed_dim=cfg.dim, patch_size=cfg.patch_size,
                                           output_scale=cfg.offset_scale)
        self.stage7 = Stage7_AnomalyMap(sigma=cfg.sigma)
        self.seg_head = DirectSegHead(in_ch=3, base_ch=cfg.seg_base_ch, out_ch=2)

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


def train(root, epochs=100, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed = cfg.random_seed
    torch.manual_seed(seed); np.random.seed(seed)
    import random; random.seed(seed)

    train_ds = MVTecCarpetDataset(root, 'train', cfg.image_size)
    val_ds = MVTecCarpetDataset(root, 'val', cfg.image_size)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

    model = P2NetMVTec(cfg).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device}  Params: {params:,}  LR: {lr}")

    # Use TotalLoss — same proven configuration as MixedPCB
    criterion = TotalLoss(lambda_smooth=cfg.lambda_smooth,
                          lambda_mag=cfg.lambda_mag,
                          lambda_seg=cfg.lambda_seg,
                          lambda_seg_direct=cfg.lambda_seg_direct,
                          lambda_cap=cfg.lambda_cap,
                          lambda_bg=cfg.lambda_bg,
                          mag_sat=cfg.mag_sat,
                          cap_threshold=cfg.cap_threshold,
                          focal_gamma=cfg.focal_gamma).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda')

    best_val = float('inf')

    for epoch in range(epochs):
        model.train()
        epoch_parts = {'total': 0, 'seg_direct': 0, 'background': 0, 'smooth': 0, 'magnitude': 0}

        for batch_idx, (images, masks) in enumerate(train_loader):
            images = images.to(device) * 2 - 1
            masks = masks.to(device)

            # Build 3-channel mask for per-paper loss functions
            mask_binary = masks.unsqueeze(1).repeat(1, 3, 1, 1)
            # class_mask for TotalLoss: 0=bg, 1=defect
            class_mask = masks.long()

            with torch.amp.autocast('cuda'):
                anomaly, offset, seg_logits = model(images)
                losses = criterion(offset, anomaly, seg_logits, mask_binary, class_mask)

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
                      f"total={losses['total'].item():.4f} dir={losses['seg_direct'].item():.4f} "
                      f"bg={losses['background'].item():.4f} mag={losses['magnitude'].item():.4f}")

        scheduler.step()
        n = len(train_loader)

        # Validation
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device) * 2 - 1
                masks = masks.to(device)
                mask_binary = masks.unsqueeze(1).repeat(1, 3, 1, 1)
                class_mask = masks.long()
                anomaly, offset, seg_logits = model(images)
                losses = criterion(offset, anomaly, seg_logits, mask_binary, class_mask)
                val_total += losses['total'].item()
        val_avg = val_total / max(len(val_loader), 1)

        print(f"=== Epoch {epoch+1}/{epochs} | "
              f"dir={epoch_parts['seg_direct']/n:.4f} bg={epoch_parts['background']/n:.4f} "
              f"sm={epoch_parts['smooth']/n:.4f} mag={epoch_parts['magnitude']/n:.4f} "
              f"| val={val_avg:.4f} ===\n")

        if val_avg < best_val:
            best_val = val_avg
            torch.save(model.state_dict(), 'p2net_mvtec_carpet_best.pt')
            print(f"  [Best] val={best_val:.4f}\n")

        if (epoch + 1) % 20 == 0:
            torch.save(model.state_dict(), f'p2net_mvtec_carpet_ep{epoch+1}.pt')

    torch.save(model.state_dict(), 'p2net_mvtec_carpet_final.pt')
    print(f"Done. Best val={best_val:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default=r'D:\mvtec_detection\carpet')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    train(args.root, args.epochs, args.lr)
