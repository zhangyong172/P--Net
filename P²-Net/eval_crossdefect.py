"""Cross-defect generalisation evaluation.

Tests whether P2-Net's anomaly map can detect defect types NEVER seen during training.
Key claim: offset/anomaly path provides general anomaly awareness beyond SegHead classification.
"""
import torch
import sys, os, argparse
import numpy as np
sys.path.insert(0, os.getcwd())

from config import cfg
from data_loader import create_dataloaders
from train_crossdefect import P2Net
from sklearn.metrics import roc_auc_score


def evaluate(model, loader, device, holdout: int):
    """Evaluate segmentation on seen classes + anomaly detection on held-out class."""
    model.eval()

    seen_classes = [c for c in range(cfg.num_classes) if c != holdout and c != 0]

    # Per-class IoU
    per_class_intersection = {c: 0.0 for c in range(cfg.num_classes)}
    per_class_union = {c: 0.0 for c in range(cfg.num_classes)}

    # Anomaly statistics for held-out vs seen
    all_anomaly = []       # anomaly scores (flattened)
    all_is_heldout = []    # 1 = held-out class pixel
    all_is_defect = []     # 1 = any defect pixel

    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device).float() / 127.5 - 1.0
            class_mask = batch['class_mask'].to(device)  # (B, H, W), full labels

            anomaly, offset, seg_logits = model(images)
            pred = seg_logits.argmax(dim=1)  # (B, H, W)

            # Per-class IoU
            for c in range(cfg.num_classes):
                pred_c = (pred == c)
                target_c = (class_mask == c)
                per_class_intersection[c] += (pred_c & target_c).sum().item()
                per_class_union[c] += (pred_c | target_c).sum().item()

            # Anomaly map statistics
            anom = anomaly.mean(dim=1)  # (B, H, W) average across 3 papers
            is_heldout = (class_mask == holdout)  # (B, H, W)
            is_defect = (class_mask > 0)

            all_anomaly.append(anom.cpu().flatten())
            all_is_heldout.append(is_heldout.cpu().flatten())
            all_is_defect.append(is_defect.cpu().flatten())

    # ── Segmentation results ──
    ious = {}
    for c in range(cfg.num_classes):
        iou = per_class_intersection[c] / (per_class_union[c] + 1e-8)
        ious[c] = iou

    seen_miou = np.mean([ious[c] for c in seen_classes])
    all_miou = np.mean([ious[c] for c in range(1, cfg.num_classes)])

    # ── Anomaly detection results ──
    flat_anom = torch.cat(all_anomaly).numpy()
    flat_heldout = torch.cat(all_is_heldout).numpy()
    flat_defect = torch.cat(all_is_defect).numpy()

    # AUROC: anomaly score → held-out defect pixel?
    # Only consider pixels that are EITHER background OR held-out
    mask_clean = (flat_defect == 0) | (flat_heldout == 1)
    auroc_heldout = roc_auc_score(flat_heldout[mask_clean], flat_anom[mask_clean])

    # Mean anomaly score by pixel type
    mean_bg = flat_anom[flat_defect == 0].mean()
    mean_seen = flat_anom[(flat_defect == 1) & (flat_heldout == 0)].mean()
    mean_heldout = flat_anom[flat_heldout == 1].mean()

    return {
        'seen_mIoU': seen_miou,
        'all_mIoU': all_miou,
        'holdout_mIoU': ious[holdout],
        'AUROC_heldout': auroc_heldout,
        'anom_bg': mean_bg,
        'anom_seen': mean_seen,
        'anom_heldout': mean_heldout,
        'per_class_iou': ious,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', type=int, default=6)
    parser.add_argument('--checkpoint', type=str, default=None)
    args = parser.parse_args()
    holdout = args.holdout
    ckpt = args.checkpoint or f'p2net_holdout{holdout}_best.pt'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Cross-Defect Evaluation: holdout class {holdout} ({cfg.class_names[holdout]})")
    print(f"Checkpoint: {ckpt}")

    # Validation data WITH all labels (no holdout)
    _, val_loader, _, val_ds = create_dataloaders(holdout_class=-1)
    print(f"Val samples: {len(val_ds)} (all 6 defect classes present)")

    model = P2Net(cfg).to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    results = evaluate(model, val_loader, device, holdout)

    print(f"{'='*65}")
    print(f"  Segmentation (SegHead)")
    print(f"{'='*65}")
    print(f"  {'Class':<20} {'IoU':>7}")
    for c in range(1, cfg.num_classes):
        marker = ' [HELDOUT]' if c == holdout else ''
        print(f"  {cfg.class_names[c]:<20} {results['per_class_iou'][c]:>7.4f}{marker}")
    print(f"  {'mIoU (seen)':<20} {results['seen_mIoU']:>7.4f}")
    print(f"  {'mIoU (all)':<20} {results['all_mIoU']:>7.4f}")

    print(f"\n{'='*65}")
    print(f"  Anomaly Map Detection (offset/anomaly path)")
    print(f"{'='*65}")
    print(f"  Mean anomaly — background:      {results['anom_bg']:.4f}")
    print(f"  Mean anomaly — seen defects:    {results['anom_seen']:.4f}")
    print(f"  Mean anomaly — heldout defects: {results['anom_heldout']:.4f}")
    print(f"  AUROC (heldout vs bg):          {results['AUROC_heldout']:.4f}")
    print(f"{'='*65}")

    # Interpretation
    ratio_seen = results['anom_seen'] / max(results['anom_bg'], 1e-6)
    ratio_heldout = results['anom_heldout'] / max(results['anom_bg'], 1e-6)
    print(f"\n  Anomaly ratio: seen/bg={ratio_seen:.1f}x  heldout/bg={ratio_heldout:.1f}x")
    if ratio_heldout > 1.5:
        print(f"  => Anomaly map DETECTS unseen defect type '{cfg.class_names[holdout]}'!")
    elif ratio_heldout > 1.2:
        print(f"  => Weak detection of unseen defect type.")
    else:
        print(f"  => Anomaly map does NOT significantly detect unseen type.")


if __name__ == '__main__':
    main()
