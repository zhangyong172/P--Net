"""Zero-shot cross-domain test: MixedPCB-trained P²-Net → MVTec AD textures.
Only evaluates anomaly AUROC (SegHead output is domain-specific, meaningless here).
"""
import torch
import sys, os
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.getcwd())
from config import cfg
from train_supervised import P2Net
from train_mvtec_supervised import MVTecCarpetDataset

CLASSES = ['carpet', 'grid', 'leather', 'tile', 'wood']
ROOT = r'D:\mvtec_detection'
CKPT = r'd:\P²-Net\weights\p2net_full_best.pt'


def evaluate_one(ckpt_path, root, device='cuda'):
    model = P2Net(cfg, ablation='full').to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt)
    model.eval()

    print(f"{'Dataset':<10} {'Samples':>8} {'AUROC':>8} {'bg':>8} {'fg':>8} {'ratio':>8}")
    print("-" * 58)
    results = []

    for cls in CLASSES:
        cls_root = f'{root}/{cls}'
        ds = MVTecCarpetDataset(cls_root, 'val', cfg.image_size)
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

        all_anom, all_labels = [], []

        with torch.no_grad():
            for images, masks in loader:
                images = images.to(device) * 2 - 1
                anomaly, offset, seg_logits = model(images)
                anom_avg = anomaly.mean(dim=1)
                all_anom.append(anom_avg.cpu().flatten())
                all_labels.append(masks.cpu().flatten())

        flat_anom = torch.cat(all_anom).numpy()
        flat_labels = torch.cat(all_labels).numpy()
        bin_labels = (flat_labels > 0.1).astype(np.float32)

        auroc = float('nan')
        anom_bg = 0; anom_fg = 0; ratio = 0

        if bin_labels.sum() > 0:
            try:
                auroc = roc_auc_score(bin_labels, flat_anom)
            except Exception:
                pass
            anom_bg = float(flat_anom[bin_labels == 0].mean()) if (bin_labels == 0).sum() > 0 else 0
            anom_fg = float(flat_anom[bin_labels == 1].mean())
            ratio = anom_fg / (anom_bg + 1e-8)

        print(f"{cls:<10} {len(ds):>8} {auroc:>8.4f} {anom_bg:>8.4f} {anom_fg:>8.4f} {ratio:>8.1f}x")
        results.append(auroc)

    valid = [r for r in results if not np.isnan(r)]
    print(f"{'MEAN':<10} {'':>8} {np.mean(valid):>8.4f}" if valid else f"{'MEAN':<10} {'':>8} {'N/A':>8}")

    print(f"\nZero-shot cross-domain anomaly AUROC: {np.mean(valid):.4f}" if valid else "\nAll failed — zero-shot not working.")


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    evaluate_one(CKPT, ROOT, device)
