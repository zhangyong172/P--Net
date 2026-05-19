"""Ablation study evaluation: multi-class metrics, offset fusion, multi-scale TTA."""
import torch
import torch.nn.functional as F
import sys, os, argparse
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
sys.path.insert(0, os.getcwd())

from config import cfg
from data_loader import create_dataloaders
from train_supervised import P2Net


def compute_per_class_iou(pred, target, num_classes):
    """Compute IoU per class. pred: (N,) LongTensor, target: (N,) LongTensor."""
    ious = []
    for c in range(num_classes):
        pred_c = (pred == c)
        target_c = (target == c)
        intersection = (pred_c & target_c).sum().item()
        union = (pred_c | target_c).sum().item()
        ious.append(intersection / (union + 1e-8))
    return ious


def offset_fusion(logits, offset, alpha=0.1):
    """Blend offset magnitude into seg logits as edge-weight.

    offset: (B, 3, 2, H, W)  — 3 papers, dx+dy per paper
    logits: (B, C, H, W)      — raw logits from SegHead
    Returns: adjusted logits (B, C, H, W)
    """
    # Offset magnitude averaged across papers and directions → (B, H, W)
    offset_mag = offset[:, :, 0] ** 2 + offset[:, :, 1] ** 2  # (B, 3, H, W)
    offset_mag = torch.sqrt(offset_mag + 1e-6).mean(dim=1)    # (B, H, W)
    edge = torch.tanh(offset_mag / offset_mag.std().clamp(min=1e-6))  # (B, H, W)
    probs = F.softmax(logits, dim=1)
    bonus = alpha * edge.unsqueeze(1) * probs  # (B, 1, H, W) * (B, C, H, W) = (B, C, H, W)
    return logits + bonus


def multi_scale_forward(model, image_320, scales=(320, 480, 640)):
    """Multi-scale TTA: average logits across scales."""
    logits_list = []
    for s in scales:
        img = F.interpolate(image_320, size=(s, s), mode='bilinear', align_corners=False)
        _, _, seg = model(img)
        seg = F.interpolate(seg, size=image_320.shape[-2:], mode='bilinear', align_corners=False)
        logits_list.append(seg)
    return torch.stack(logits_list).mean(dim=0)


def evaluate(model, loader, device, ablation='full', multi_scale=False):
    """Return dict of multi-class metrics computed across the whole loader."""
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device).float() / 127.5 - 1.0
            class_mask = batch['class_mask'].to(device)  # (B, H, W) LongTensor

            _, offset, seg_logits = model(images)

            if ablation in ('full', 'no_stage4') and cfg.multi_scale_eval and multi_scale:
                seg_logits = multi_scale_forward(model, images)

            # Offset fusion
            if ablation in ('full', 'no_stage4') and offset is not None:
                seg_logits = offset_fusion(seg_logits, offset, alpha=cfg.offset_fusion_alpha)

            pred = seg_logits.argmax(dim=1)  # (B, H, W)
            all_preds.append(pred.cpu().flatten())
            all_targets.append(class_mask.cpu().flatten())

    preds = torch.cat(all_preds).long().numpy()
    targets = torch.cat(all_targets).long().numpy()

    num_classes = cfg.num_classes
    per_class_iou = compute_per_class_iou(
        torch.tensor(preds), torch.tensor(targets), num_classes)

    # mIoU (skip background, or include all)
    miou_all = np.mean(per_class_iou)
    miou_fg = np.mean(per_class_iou[1:])  # foreground only

    # Per-class F1
    per_class_f1 = []
    for c in range(1, num_classes):  # skip background
        pred_c = (preds == c).astype(np.int32)
        target_c = (targets == c).astype(np.int32)
        f1_c = f1_score(target_c, pred_c, zero_division=0)
        per_class_f1.append(f1_c)
    macro_f1 = np.mean(per_class_f1)

    # Overall pixel accuracy
    pixel_acc = (preds == targets).mean()

    # Global (binary) metrics for backward-compat comparison
    pred_bin = (preds > 0).astype(np.int32)
    target_bin = (targets > 0).astype(np.int32)
    global_f1 = f1_score(target_bin, pred_bin, zero_division=0)
    global_precision = precision_score(target_bin, pred_bin, zero_division=0)
    global_recall = recall_score(target_bin, pred_bin, zero_division=0)

    return {
        'mIoU': miou_all,
        'mIoU_fg': miou_fg,
        'PixelAcc': pixel_acc,
        'MacroF1': macro_f1,
        'F1_global': global_f1,
        'Precision': global_precision,
        'Recall': global_recall,
        'PerClassIoU': per_class_iou,
        'PerClassF1': per_class_f1,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoints', nargs=3, default=[
        'p2net_full_best.pt',
        'p2net_no_stage4_best.pt',
        'p2net_no_cross_best.pt',
    ], help='Paths to the 3 best checkpoints (full, no_stage4, no_cross)')
    parser.add_argument('--multi_scale', action='store_true', default=False,
                        help='Enable multi-scale TTA (requires dynamic pos embed, not yet supported)')
    args = parser.parse_args()

    multi_scale = args.multi_scale

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Multi-scale TTA: {multi_scale}")
    print(f"Num classes: {cfg.num_classes}")
    print(f"Class names: {cfg.class_names}\n")

    _, val_loader, _, val_ds = create_dataloaders()
    print(f"Validation samples: {len(val_ds)}")
    print(f"{'='*80}")

    names = ['full', 'no_stage4', 'no_cross']
    results = {}

    for name, ckpt_path in zip(names, args.checkpoints):
        if not os.path.exists(ckpt_path):
            print(f"\n--- {name} ---")
            print(f"  Checkpoint: {ckpt_path}  [NOT FOUND — skipping]")
            continue

        print(f"\n--- {name} ---")
        print(f"  Checkpoint: {ckpt_path}")

        model = P2Net(cfg, ablation=name).to(device)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)
        params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {params:,}")

        metrics = evaluate(model, val_loader, device, ablation=name,
                          multi_scale=multi_scale)
        results[name] = metrics

        print(f"  mIoU      = {metrics['mIoU']:.4f}")
        print(f"  mIoU_fg   = {metrics['mIoU_fg']:.4f}")
        print(f"  PixelAcc  = {metrics['PixelAcc']:.4f}")
        print(f"  Macro F1  = {metrics['MacroF1']:.4f}")
        print(f"  F1 (bin)  = {metrics['F1_global']:.4f}")
        print(f"  Precision = {metrics['Precision']:.4f}")
        print(f"  Recall    = {metrics['Recall']:.4f}")

        # Per-class breakdown
        print(f"  {'Class':<18} {'IoU':>7} {'F1':>7}")
        for c in range(1, cfg.num_classes):
            print(f"  {cfg.class_names[c]:<18} {metrics['PerClassIoU'][c]:>7.4f} {metrics['PerClassF1'][c-1]:>7.4f}")

    # ── Comparison table ──
    active = [n for n in names if n in results]
    if len(active) >= 2:
        print(f"\n{'='*80}")
        print(f"{'ABLATION COMPARISON':^80}")
        print(f"{'='*80}")
        cols = '  '.join(f"{n:>10}" for n in active)
        header = f"{'Metric':<14} {cols}"
        print(header)
        print('-' * (14 + 12 * len(active)))
        for metric in ['mIoU', 'mIoU_fg', 'PixelAcc', 'MacroF1', 'F1_global', 'Precision', 'Recall']:
            vals = [results[m][metric] for m in active]
            vals_str = '  '.join(f"{v:>10.4f}" for v in vals)
            row = f"{metric:<14} {vals_str}"
            best_idx = np.argmax(vals)
            row += f"   best: {active[best_idx]}"
            print(row)
        print('=' * 80)


if __name__ == '__main__':
    main()
