"""SOTA baseline training for PCB defect segmentation.

Baselines:
  - SegFormer  (NeurIPS 2021) — transformer + MLP decoder
  - Mask2Former (CVPR 2022)   — mask classification
  - UPerNet + EfficientNet-B4  — CNN + multi-scale decoder

Strict fair protocol: same epochs, lr, scheduler, loss, augmentation, resolution.
Each model uses its own standard normalization (ImageNet stats), applied either
internally (smp) or explicitly (Mask2Former).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import sys, os, argparse
sys.path.insert(0, os.getcwd())

from config import cfg

# HuggingFace mirror for mainland China
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

# ImageNet normalization (used for Mask2Former)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_model(arch: str, encoder: str = 'resnet34', num_classes: int = 7,
                pretrained: bool = True):
    """Build a segmentation model.

    All models use pretrained weights by default (ImageNet for smp models,
    ADE20K semantic for Mask2Former).
    """
    if arch in ('segformer', 'upernet'):
        import segmentation_models_pytorch as smp
        encoder_weights = 'imagenet' if pretrained else None

        if arch == 'segformer':
            model = smp.Segformer(encoder_name='mit_b2', encoder_weights=encoder_weights,
                                  in_channels=3, classes=num_classes)
        elif arch == 'upernet':
            model = smp.UPerNet(encoder_name=encoder, encoder_weights=encoder_weights,
                                in_channels=3, classes=num_classes)
        return model

    elif arch == 'mask2former':
        from transformers import Mask2FormerForUniversalSegmentation
        model = Mask2FormerForUniversalSegmentation.from_pretrained(
            'facebook/mask2former-swin-tiny-ade-semantic',
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )
        return model

    raise ValueError(f"Unknown architecture: {arch}")


def create_mixedpcb_loaders(batch_size=None, target_size=None):
    from data_loader import create_dataloaders
    return create_dataloaders(batch_size=batch_size, target_size=target_size, augment=True)


def create_deeppcb_loaders(data_root, batch_size=None, target_size=None):
    from dataset_deeppcb import create_deeppcb_split
    bs = batch_size or cfg.batch_size
    ts = target_size or cfg.image_size
    return create_deeppcb_split(data_root=data_root, target_size=ts, batch_size=bs)


class MultiClassDiceLoss(nn.Module):
    """Dice loss for multi-class segmentation (excluding background)."""
    def forward(self, pred, target):
        num_classes = pred.shape[1]
        dice_sum = 0.0
        count = 0
        for c in range(1, num_classes):
            pred_c = pred[:, c]
            target_c = (target == c).float()
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            dice = (2.0 * intersection + 1.0) / (union + 1.0)
            if target_c.sum() > 0:
                dice_sum += dice
                count += 1
        if count == 0:
            return torch.tensor(0.0, device=pred.device)
        return 1.0 - dice_sum / count


def preprocess(images, arch):
    """Apply model-specific normalization to [0,255] uint8-range float tensors.

    smp models: x/255 → model handles ImageNet normalization internally.
    Mask2Former: x/255 + explicit ImageNet normalization.
    """
    images = images.float() / 255.0
    if arch == 'mask2former':
        mean = IMAGENET_MEAN.to(images.device)
        std = IMAGENET_STD.to(images.device)
        images = (images - mean) / std
    return images


def mask2former_forward(model, images):
    """Mask2Former forward: combine mask+class logits into per-pixel output."""
    out = model(images)
    mask_logits = out.masks_queries_logits       # (B, N, h, w)
    class_logits = out.class_queries_logits       # (B, N, C)

    class_probs = F.softmax(class_logits, dim=-1)  # (B, N, C)
    mask_probs = mask_logits.sigmoid()              # (B, N, h, w)
    output = torch.einsum('bqc,bqhw->bchw', class_probs, mask_probs)

    output = F.interpolate(output, size=images.shape[-2:], mode='bilinear',
                           align_corners=False)
    return output


def train_baseline(arch: str, dataset: str, encoder: str = 'resnet34',
                   epochs: int = 100, lr: float = 1e-4, batch_size: int = 8,
                   data_root: str = None, target_size: int = None,
                   pretrained: bool = True):
    """Train a single baseline model with strict fair protocol."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ts = target_size or cfg.image_size
    bs = batch_size or cfg.batch_size

    print(f"\n{'='*60}")
    print(f"  Baseline: {arch} | Dataset: {dataset} | Encoder: {encoder}")
    print(f"  Pretrained: {pretrained} | Epochs: {epochs} | LR: {lr} | BS: {bs}")
    print(f"{'='*60}\n")

    # ── Data ──
    if dataset == 'mixedpcb':
        train_loader, val_loader, train_ds, val_ds = create_mixedpcb_loaders(
            batch_size=bs, target_size=ts)
    elif dataset == 'deeppcb':
        d_root = data_root or r'D:\DeepPCB-master\DeepPCB-master\PCBData'
        train_loader, val_loader, test_loader, train_ds, val_ds, test_ds, *_ = \
            create_deeppcb_loaders(data_root=d_root, batch_size=bs, target_size=ts)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Image size: {ts}")

    # ── Model ──
    model = build_model(arch, encoder=encoder, num_classes=cfg.num_classes,
                        pretrained=pretrained).to(device)
    model.train()
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")

    # ── Optimizer ──
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ── Loss ──
    ce_loss = nn.CrossEntropyLoss()
    dice_loss = MultiClassDiceLoss()
    scaler = torch.amp.GradScaler('cuda')

    # ── Checkpoint tag ──
    tag = f'baseline_{arch}_{dataset}_{encoder}'

    # ── Training loop ──
    best_val = float('inf')
    for epoch in range(epochs):
        model.train()
        epoch_ce, epoch_dice = 0.0, 0.0

        for batch_idx, batch in enumerate(train_loader):
            images = batch['image'].to(device)
            images = preprocess(images, arch)
            class_mask = batch['class_mask'].to(device).long()

            with torch.amp.autocast('cuda'):
                if arch == 'mask2former':
                    output = mask2former_forward(model, images)
                else:
                    output = model(images)
                    if isinstance(output, dict):
                        output = output['out']

                loss_ce = ce_loss(output, class_mask)
                prob = torch.softmax(output, dim=1)
                loss_dice = dice_loss(prob, class_mask)
                loss = loss_ce + loss_dice

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_ce += loss_ce.item()
            epoch_dice += loss_dice.item()

            if batch_idx % 20 == 0:
                print(f"Epoch {epoch+1:3d}/{epochs} Batch {batch_idx:3d}/{len(train_loader)} | "
                      f"ce={loss_ce.item():.4f} dice={loss_dice.item():.4f}")

        scheduler.step()
        n = max(len(train_loader), 1)

        # ── Validation ──
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device)
                images = preprocess(images, arch)
                class_mask = batch['class_mask'].to(device).long()

                if arch == 'mask2former':
                    output = mask2former_forward(model, images)
                else:
                    output = model(images)
                    if isinstance(output, dict):
                        output = output['out']

                val_ce = ce_loss(output, class_mask)
                prob = torch.softmax(output, dim=1)
                val_dice = dice_loss(prob, class_mask)
                val_total += (val_ce + val_dice).item()
        val_avg = val_total / max(len(val_loader), 1)

        print(f"\n=== Epoch {epoch+1}/{epochs} lr={scheduler.get_last_lr()[0]:.2e} ===")
        print(f"  train: ce={epoch_ce/n:.4f}  dice={epoch_dice/n:.4f}")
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


def main():
    parser = argparse.ArgumentParser(description='SOTA Baseline Training')
    parser.add_argument('--arch', type=str, default='segformer',
                        choices=['segformer', 'mask2former', 'upernet'])
    parser.add_argument('--dataset', type=str, default='deeppcb',
                        choices=['mixedpcb', 'deeppcb'])
    parser.add_argument('--encoder', type=str, default='resnet34',
                        help='Backbone encoder (upernet: timm-efficientnet-b4)')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--data_root', type=str,
                        default=r'D:\DeepPCB-master\DeepPCB-master\PCBData')
    parser.add_argument('--target_size', type=int, default=None)
    parser.add_argument('--scratch', action='store_true',
                        help='Train from scratch (no pretrained weights)')
    parser.add_argument('--all', action='store_true',
                        help='Train all architectures sequentially')
    args = parser.parse_args()

    DEFAULT_ENCODERS = {
        'segformer': 'mit_b2',
        'mask2former': 'swin_tiny',
        'upernet': 'resnet50',
    }

    if args.all:
        archs = ['segformer', 'mask2former', 'upernet']
        for arch in archs:
            encoder = DEFAULT_ENCODERS.get(arch, args.encoder)
            train_baseline(arch=arch, dataset=args.dataset, encoder=encoder,
                          epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                          data_root=args.data_root, target_size=args.target_size,
                          pretrained=not args.scratch)
    else:
        encoder = DEFAULT_ENCODERS.get(args.arch, args.encoder)
        train_baseline(arch=args.arch, dataset=args.dataset, encoder=encoder,
                      epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                      data_root=args.data_root, target_size=args.target_size,
                      pretrained=not args.scratch)


if __name__ == '__main__':
    main()
