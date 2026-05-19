"""Anomaly detection evaluation — the core P²-Net metric.

Evaluates the anomaly map (from offset/papers, no SegHead) as a defect detector.
Metrics: AUROC, AP, FPR@95%TPR.

SOTA baselines (SegFormer/Mask2Former/UPerNet) have NO anomaly output —
this is P²-Net's unique capability.
"""
import torch
import sys, os, argparse
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
sys.path.insert(0, os.getcwd())

from config import cfg
from stages.stage1_paper_gen import Stage1_PaperGen
from stages.stage2_encoding import Stage2_Encoding
from stages.stage3_front_transformer import Stage3_FrontTransformer
from stages.stage4_cross_attention import Stage4_CrossAttentionBottleneck
from stages.stage5_rear_transformer import Stage5_RearTransformer
from stages.stage6_offset_decoder import Stage6_OffsetDecoder
from stages.stage7_anomaly_map import Stage7_AnomalyMap


class AnomalyEvalModel(torch.nn.Module):
    """P²-Net truncated at anomaly output — no SegHead needed for anomaly eval."""
    def __init__(self, ablation='full'):
        super().__init__()
        self.ablation = ablation
        self.stage1 = Stage1_PaperGen(edge_weight=cfg.edge_weight, learnable=cfg.learnable_stage1)
        self.stage2 = Stage2_Encoding(img_size=cfg.image_size, patch_size=cfg.patch_size,
                                      embed_dim=cfg.dim)
        self.stage3 = Stage3_FrontTransformer(dim=cfg.dim, num_heads=cfg.num_heads,
                                              num_layers=cfg.front_layers)
        if ablation in ('full', 'no_stage4'):
            if ablation == 'full':
                self.stage4 = Stage4_CrossAttentionBottleneck(dim=cfg.dim, num_heads=cfg.num_heads,
                                                              window_size=cfg.window_size)
            self.stage5 = Stage5_RearTransformer(dim=cfg.dim, num_heads=cfg.num_heads,
                                                 num_layers=cfg.rear_layers)
            self.stage6 = Stage6_OffsetDecoder(embed_dim=cfg.dim, patch_size=cfg.patch_size, output_scale=cfg.offset_scale)
            self.stage7 = Stage7_AnomalyMap(sigma=cfg.sigma)

    def forward(self, x):
        papers = self.stage1(x)
        tokens = self.stage2(papers)
        tokens = self.stage3(tokens)
        if self.ablation == 'full':
            tokens = self.stage4(tokens)
        if self.ablation in ('full', 'no_stage4'):
            tokens = self.stage5(tokens)
            offset = self.stage6(tokens, papers)
            anomaly = self.stage7(papers, offset)
            return anomaly
        return None


def evaluate_anomaly(model, loader, device):
    """Evaluate anomaly map as binary defect detector.

    Returns AUROC, AP, FPR@95%TPR at image level and pixel level.
    """
    model.eval()
    all_anom_pixels = []   # anomaly scores (per pixel)
    all_defect_pixels = []  # binary labels
    all_anom_img = []       # image-level anomaly (max or mean)
    all_defect_img = []     # image-level label (has any defect?)

    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device).float() / 127.5 - 1.0
            class_mask = batch['class_mask'].to(device)

            anomaly = model(images)  # (B, 3, H, W) or None

            if anomaly is None:
                continue

            # Per-paper anomaly → average across 3 papers
            anom_avg = anomaly.mean(dim=1)  # (B, H, W)
            defect_bin = (class_mask > 0)    # (B, H, W): any defect class

            for b in range(images.shape[0]):
                anom = anom_avg[b].cpu().flatten()
                defect = defect_bin[b].cpu().flatten()
                all_anom_pixels.append(anom.numpy())
                all_defect_pixels.append(defect.numpy())

                # Image-level
                all_anom_img.append(float(anom.max()))
                all_defect_img.append(1 if defect.sum() > 0 else 0)

    flat_anom = np.concatenate(all_anom_pixels)
    flat_defect = np.concatenate(all_defect_pixels)
    img_anom = np.array(all_anom_img)
    img_defect = np.array(all_defect_img)

    # Pixel-level
    pixel_auroc = roc_auc_score(flat_defect, flat_anom)
    pixel_ap = average_precision_score(flat_defect, flat_anom)

    # Image-level (does model flag any anomaly in defective images?)
    if len(np.unique(img_defect)) >= 2:
        img_auroc = roc_auc_score(img_defect, img_anom)
        img_ap = average_precision_score(img_defect, img_anom)
    else:
        img_auroc = img_ap = float('nan')

    # FPR @ 95% TPR
    fpr, tpr, _ = roc_curve(flat_defect, flat_anom)
    tpr95_idx = np.searchsorted(tpr, 0.95)
    fpr_at_95 = float(fpr[min(tpr95_idx, len(fpr) - 1)])

    return {
        'pixel_auroc': pixel_auroc,
        'pixel_ap': pixel_ap,
        'image_auroc': img_auroc,
        'image_ap': img_ap,
        'fpr_at_95tpr': fpr_at_95,
    }


def evaluate_per_class_anomaly(model, loader, device):
    """Per-class anomaly AUROC — how detectable is each defect type?"""
    model.eval()
    from collections import defaultdict
    class_anom = defaultdict(list)
    class_defect = defaultdict(list)

    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device).float() / 127.5 - 1.0
            class_mask = batch['class_mask'].to(device)  # (B, H, W)

            anomaly = model(images)
            if anomaly is None:
                continue
            anom_avg = anomaly.mean(dim=1)  # (B, H, W)

            for c in range(1, cfg.num_classes):
                for b in range(images.shape[0]):
                    cm = class_mask[b]
                    defect_bin = (cm == c)
                    total_defect = defect_bin.sum().item()
                    if total_defect == 0:
                        continue
                    anom_vals = anom_avg[b].cpu().flatten().numpy()
                    defect_vals = defect_bin.cpu().flatten().numpy()
                    class_anom[c].append(anom_vals)
                    class_defect[c].append(defect_vals)

    results = {}
    for c in range(1, cfg.num_classes):
        if not class_anom[c]:
            results[c] = {'auroc': float('nan'), 'ap': float('nan'), 'pixels': 0}
            continue
        a = np.concatenate(class_anom[c])
        d = np.concatenate(class_defect[c])
        results[c] = {
            'auroc': roc_auc_score(d, a),
            'ap': average_precision_score(d, a),
            'pixels': int(d.sum()),
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--ablation', type=str, default='full',
                        choices=['full', 'no_stage4'])
    parser.add_argument('--data_root', type=str,
                        default=r'D:\DeepPCB-master\DeepPCB-master\PCBData')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Anomaly Detection Evaluation")
    print(f"Checkpoint: {args.checkpoint}  Ablation: {args.ablation}")
    print(f"Device: {device}\n")

    from dataset_deeppcb import create_deeppcb_split
    _, _, test_loader, _, _, test_ds, _, _, test_grp = create_deeppcb_split(
        data_root=args.data_root, target_size=cfg.image_size, batch_size=cfg.batch_size)
    print(f"Test: {len(test_ds)} samples, groups: {test_grp}\n")

    model = AnomalyEvalModel(ablation=args.ablation).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {params:,}\n")

    # ── Global AUROC ──
    print("=" * 50)
    print("  GLOBAL ANOMALY DETECTION")
    print("=" * 50)
    metrics = evaluate_anomaly(model, test_loader, device)
    print(f"  Pixel AUROC:      {metrics['pixel_auroc']:.4f}")
    print(f"  Pixel AP:         {metrics['pixel_ap']:.4f}")
    print(f"  Image AUROC:      {metrics['image_auroc']:.4f}")
    print(f"  Image AP:         {metrics['image_ap']:.4f}")
    print(f"  FPR @ 95% TPR:    {metrics['fpr_at_95tpr']:.4f}")

    # ── Per-class ──
    print(f"\n{'='*50}")
    print(f"  PER-CLASS ANOMALY AUROC")
    print(f"{'='*50}")
    print(f"  {'Class':<20} {'AUROC':>7} {'AP':>7} {'Pixels':>8}")
    print(f"  {'-'*42}")
    per_class = evaluate_per_class_anomaly(model, test_loader, device)
    for c in range(1, cfg.num_classes):
        r = per_class[c]
        print(f"  {cfg.class_names[c]:<20} {r['auroc']:>7.4f} {r['ap']:>7.4f} {r['pixels']:>8d}")

    # Valid class average
    valid_aurocs = [r['auroc'] for r in per_class.values() if not np.isnan(r['auroc'])]
    valid_aps = [r['ap'] for r in per_class.values() if not np.isnan(r['ap'])]
    print(f"  {'-'*42}")
    print(f"  {'Mean':<20} {np.mean(valid_aurocs):>7.4f} {np.mean(valid_aps):>7.4f}")


if __name__ == '__main__':
    main()
