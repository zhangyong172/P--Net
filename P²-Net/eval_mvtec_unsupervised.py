"""Evaluate P²-Net unsupervised on MVTec carpet — anomaly detection AUROC only."""
import torch
import sys, os, argparse
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.getcwd())
from config import cfg
from train_mvtec_unsupervised import P2NetUnsup, MVTecNormalDataset
from train_mvtec_supervised import MVTecCarpetDataset


def evaluate(ckpt_path, root, device='cuda'):
    # Use the full val dataset (good + defect) for AUROC evaluation
    ds = MVTecCarpetDataset(root, 'val', cfg.image_size)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    print(f"Test samples: {len(ds)}")

    model = P2NetUnsup(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt)
    model.eval()

    all_anom, all_labels = [], []

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device) * 2 - 1
            anomaly, offset = model(images)

            # Average anomaly across 3 papers
            anom_avg = anomaly.mean(dim=1)
            all_anom.append(anom_avg.cpu().flatten())
            all_labels.append(masks.cpu().flatten())

    flat_anom = torch.cat(all_anom).numpy()
    flat_labels = torch.cat(all_labels).numpy()
    binary_labels = (flat_labels > 0.1).astype(np.float32)

    auroc = float('nan')
    anom_bg = float(flat_anom[binary_labels == 0].mean()) if (binary_labels == 0).sum() > 0 else 0
    anom_fg = 0
    ratio = 0

    if binary_labels.sum() > 0:
        auroc = roc_auc_score(binary_labels, flat_anom)
        anom_fg = float(flat_anom[binary_labels == 1].mean())
        ratio = anom_fg / (anom_bg + 1e-8)

    print(f"\n=== MVTec Carpet Unsupervised Evaluation ===")
    print(f"AUROC={auroc:.4f} bg={anom_bg:.4f} fg={anom_fg:.4f} ratio={ratio:.1f}x")

    # Check if anomaly values are meaningful (not all zeros)
    print(f"Anomaly range: [{flat_anom.min():.6f}, {flat_anom.max():.6f}]")
    print(f"Anomaly mean/std: {flat_anom.mean():.6f} / {flat_anom.std():.6f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default='p2net_mvtec_unsup_best.pt')
    parser.add_argument('--root', type=str, default=r'D:\mvtec_detection\carpet')
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    evaluate(args.ckpt, args.root, device)
