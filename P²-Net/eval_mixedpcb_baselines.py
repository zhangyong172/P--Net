"""Evaluate SOTA baselines on MixedPCB validation set."""
import torch
import torch.nn.functional as F
import sys, os, argparse
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
sys.path.insert(0, os.getcwd())

from config import cfg
from data_loader import create_dataloaders
from train_baselines import build_model

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def mask2former_forward(model, images):
    out = model(images)
    mask_logits = out.masks_queries_logits
    class_logits = out.class_queries_logits
    class_probs = F.softmax(class_logits, dim=-1)
    mask_probs = mask_logits.sigmoid()
    output = torch.einsum('bqc,bqhw->bchw', class_probs, mask_probs)
    return F.interpolate(output, size=images.shape[-2:], mode='bilinear',
                         align_corners=False)


def evaluate_baseline(model, loader, device, arch):
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device)
            class_mask = batch['class_mask'].to(device)

            if images.dim() == 3:
                images = images.unsqueeze(0)
            if images.max() > 1.1:
                images = images.float() / 255.0

            if arch == 'mask2former':
                images = (images - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
                output = mask2former_forward(model, images)
            else:
                output = model(images)
                if isinstance(output, dict):
                    output = output['out']

            pred = output.argmax(dim=1)
            all_preds.append(pred.cpu().flatten())
            all_targets.append(class_mask.cpu().flatten())

    preds = torch.cat(all_preds).long().numpy()
    targets = torch.cat(all_targets).long().numpy()

    per_class_iou = []
    per_class_f1 = []
    for c in range(cfg.num_classes):
        pred_c = (preds == c).astype(int)
        target_c = (targets == c).astype(int)
        inter = (pred_c & target_c).sum()
        union = (pred_c | target_c).sum()
        per_class_iou.append(inter / max(union, 1))
        if c > 0:
            per_class_f1.append(f1_score(target_c, pred_c, zero_division=0))

    pred_bin = (preds > 0).astype(int)
    target_bin = (targets > 0).astype(int)

    return {
        'mIoU': float(np.mean(per_class_iou)),
        'mIoU_fg': float(np.mean(per_class_iou[1:])),
        'MacroF1': float(np.mean(per_class_f1)),
        'PixelAcc': float((preds == targets).mean()),
        'F1': float(f1_score(target_bin, pred_bin, zero_division=0)),
        'Precision': float(precision_score(target_bin, pred_bin, zero_division=0)),
        'Recall': float(recall_score(target_bin, pred_bin, zero_division=0)),
        'PerClassIoU': per_class_iou,
        'PerClassF1': per_class_f1,
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"MixedPCB Baseline Evaluation")
    print(f"Device: {device}\n")

    _, val_loader, _, val_ds = create_dataloaders(augment=False)
    print(f"Validation samples: {len(val_ds)}\n")

    configs = [
        ('segformer', 'mit_b2'),
        ('mask2former', 'swin_tiny'),
        ('upernet', 'resnet50'),
    ]

    results = {}

    for arch, encoder in configs:
        ckpt_path = f'baseline_{arch}_mixedpcb_{encoder}_best.pt'
        if not os.path.exists(ckpt_path):
            print(f"[{arch}] Checkpoint not found: {ckpt_path}")
            continue

        print(f"{'='*60}")
        print(f"  {arch} ({encoder})")
        print(f"{'='*60}")

        model = build_model(arch, encoder=encoder, num_classes=cfg.num_classes,
                           pretrained=False).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        params = sum(p.numel() for p in model.parameters())
        print(f"Params: {params:,}")

        metrics = evaluate_baseline(model, val_loader, device, arch)
        results[f'Baseline_{arch}'] = metrics

        print(f"  mIoU:      {metrics['mIoU']:.4f}")
        print(f"  mIoU_fg:   {metrics['mIoU_fg']:.4f}")
        print(f"  Macro F1:  {metrics['MacroF1']:.4f}")
        print(f"  PixelAcc:  {metrics['PixelAcc']:.4f}")
        print(f"  F1 (bin):  {metrics['F1']:.4f}")
        print(f"  Precision: {metrics['Precision']:.4f}")
        print(f"  Recall:    {metrics['Recall']:.4f}")

    if results:
        print(f"\n{'='*60}")
        print(f"  MIXEDPCB BASELINE COMPARISON")
        print(f"{'='*60}")
        header = f"{'Method':<22} {'mIoU':>7} {'F1':>7} {'Prec':>7} {'Recall':>7}"
        print(header)
        print('-' * 55)
        for name, m in results.items():
            print(f"{name:<22} {m['mIoU']:>7.4f} {m['F1']:>7.4f} {m['Precision']:>7.4f} {m['Recall']:>7.4f}")
        print('=' * 60)

    print('\nDone.')


if __name__ == '__main__':
    main()
