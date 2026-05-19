"""Evaluate P2-Net on MVTec carpet: segmentation IoU/F1 + anomaly AUROC/ratio."""
import torch
import sys, os, argparse
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.getcwd())
from config import cfg
from train_mvtec_supervised import P2NetMVTec, MVTecCarpetDataset


def evaluate(ckpt_path, root, device='cuda'):
    ds = MVTecCarpetDataset(root, 'val', cfg.image_size)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    print(f"Test samples: {len(ds)}")

    model = P2NetMVTec(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt)
    model.eval()

    all_preds, all_targets = [], []
    all_anom, all_mask_bin = [], []

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device) * 2 - 1
            masks = masks.to(device)

            anomaly, offset, seg_logits = model(images)

            # Segmentation: 2-class (bg/defect)
            pred = seg_logits.argmax(dim=1)
            all_preds.append(pred.cpu())
            all_targets.append(masks.long().cpu())

            # Anomaly: average across 3 papers
            anom_avg = anomaly.mean(dim=1)
            all_anom.append(anom_avg.cpu().flatten())
            all_mask_bin.append(masks.cpu().flatten())

    # Segmentation metrics
    preds = torch.cat(all_preds).long()
    targets = torch.cat(all_targets).long()

    # Binary: bg(0) / defect(1)
    ious, f1s = [], []
    for c in range(2):
        pred_c = (preds == c)
        target_c = (targets == c)
        inter = (pred_c & target_c).sum().float()
        union = (pred_c | target_c).sum().float()
        iou = (inter + 1e-8) / (union + 1e-8)
        ious.append(iou.item())

        tp = inter
        fp = pred_c.sum() - tp
        fn = target_c.sum() - tp
        p = tp / (tp + fp + 1e-8)
        r = tp / (tp + fn + 1e-8)
        f1 = 2 * p * r / (p + r + 1e-8)
        f1s.append(f1.item())

    # Anomaly metrics
    flat_anom = torch.cat(all_anom).numpy()
    flat_labels = torch.cat(all_mask_bin).numpy()

    auroc = float('nan')
    anom_bg = float(flat_anom[flat_labels == 0].mean()) if (flat_labels == 0).sum() > 0 else 0
    anom_fg = 0
    ratio = 0
    if flat_labels.sum() > 0:
        auroc = roc_auc_score(flat_labels, flat_anom)
        anom_fg = float(flat_anom[flat_labels == 1].mean())
        ratio = anom_fg / (anom_bg + 1e-8)

    print(f"\n=== MVTec Carpet Evaluation ===")
    print(f"Segmentation: IoU_bg={ious[0]:.4f} IoU_fg={ious[1]:.4f} mIoU={np.mean(ious):.4f} F1_fg={f1s[1]:.4f}")
    print(f"Anomaly: AUROC={auroc:.4f} bg={anom_bg:.4f} fg={anom_fg:.4f} ratio={ratio:.1f}x")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default='p2net_mvtec_carpet_best.pt')
    parser.add_argument('--root', type=str, default=r'D:\mvtec_detection\carpet')
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    evaluate(args.ckpt, args.root, device)
