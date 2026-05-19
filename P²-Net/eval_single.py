"""Quick single-model evaluation for ablation experiments.
Evaluates both segmentation (F1/Precision/Recall) and anomaly detection (AUROC/AP).
"""
import torch, sys, os, argparse
import numpy as np
from sklearn.metrics import (f1_score, precision_score, recall_score,
                              roc_auc_score, average_precision_score)
sys.path.insert(0, os.getcwd())

from config import cfg
from data_loader import create_dataloaders
from train_supervised import P2Net


def evaluate_single(ckpt_path, ablation='full'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, val_loader, _, _ = create_dataloaders()

    if ablation == 'fixed_paper':
        cfg.learnable_stage1 = False
        model = P2Net(cfg, ablation='full').to(device)
    elif ablation in ('no_mag', 'no_bg', 'no_smooth', 'no_seg', 'bce_only', 'dice_only'):
        model = P2Net(cfg, ablation='full').to(device)
    else:
        model = P2Net(cfg, ablation=ablation).to(device)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    all_preds, all_targets = [], []
    all_anom, all_defect = [], []
    has_offset = ablation != 'no_cross'

    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device).float() / 127.5 - 1.0
            class_mask = batch['class_mask'].to(device)
            anomaly, offset, seg_logits = model(images)

            # Segmentation
            if has_offset and offset is not None:
                offset_mag = offset[:, :, 0] ** 2 + offset[:, :, 1] ** 2
                offset_mag = torch.sqrt(offset_mag + 1e-6).mean(dim=1)
                edge = torch.tanh(offset_mag / offset_mag.std().clamp(min=1e-6))
                probs = torch.softmax(seg_logits, dim=1)
                seg_logits = seg_logits + 0.1 * edge.unsqueeze(1) * probs

            pred = seg_logits.argmax(dim=1)
            all_preds.append(pred.cpu().flatten())
            all_targets.append(class_mask.cpu().flatten())

            # Anomaly detection
            if has_offset and anomaly is not None:
                anom_avg = anomaly.mean(dim=1)  # (B, H, W) — avg across 3 papers
                all_anom.append(anom_avg.cpu().flatten())
                all_defect.append((class_mask > 0).cpu().flatten().float())

    preds = torch.cat(all_preds).long().numpy()
    targets = torch.cat(all_targets).long().numpy()
    pred_bin = (preds > 0).astype(np.int32)
    target_bin = (targets > 0).astype(np.int32)

    results = {
        'F1': f1_score(target_bin, pred_bin, zero_division=0),
        'Precision': precision_score(target_bin, pred_bin, zero_division=0),
        'Recall': recall_score(target_bin, pred_bin, zero_division=0),
    }

    if all_anom:
        anom_arr = torch.cat(all_anom).numpy()
        defect_arr = torch.cat(all_defect).numpy().astype(np.int32)
        results['AUROC'] = roc_auc_score(defect_arr, anom_arr)
        results['AP'] = average_precision_score(defect_arr, anom_arr)
        # Foreground/background ratio
        bg_mean = anom_arr[defect_arr == 0].mean()
        fg_mean = anom_arr[defect_arr == 1].mean()
        results['Ratio'] = fg_mean / (bg_mean + 1e-8)

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--ablation', type=str, default='full')
    args = parser.parse_args()
    m = evaluate_single(args.ckpt, args.ablation)
    print(f"F1={m['F1']:.4f} Precision={m['Precision']:.4f} Recall={m['Recall']:.4f}", end='')
    if 'AUROC' in m:
        print(f" AUROC={m['AUROC']:.4f} AP={m['AP']:.4f} Ratio={m['Ratio']:.1f}x")
    else:
        print()
