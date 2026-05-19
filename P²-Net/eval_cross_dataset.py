"""Cross-dataset generalisation evaluation.

Tests P2-Net and baselines across datasets:
  - Train on MixedPCB → test on DeepPCB (and vice versa)
  - Measures cross-domain robustness
"""
import torch
import torch.nn.functional as F
import sys, os, argparse
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
sys.path.insert(0, os.getcwd())

from config import cfg
from dataset_deeppcb import create_deeppcb_split
from data_loader import create_dataloaders
from eval_deeppcb import P2NetEval, offset_fusion


def evaluate_seg(model, loader, device, use_fusion=False):
    """Run multi-class evaluation on a loader. Returns metrics dict."""
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device).float() / 127.5 - 1.0
            class_mask = batch['class_mask'].to(device)

            if isinstance(model, P2NetEval):
                anomaly, offset, seg_logits = model(images)
                if use_fusion and offset is not None:
                    seg_logits = offset_fusion(seg_logits, offset, alpha=cfg.offset_fusion_alpha)
            else:
                img = images * 0.5 + 0.5  # [-1,1] -> [0,1] for smp models
                output = model(img)
                seg_logits = output['out'] if isinstance(output, dict) else output

            pred = seg_logits.argmax(dim=1)
            all_preds.append(pred.cpu().flatten())
            all_targets.append(class_mask.cpu().flatten())

    preds = torch.cat(all_preds).long().numpy()
    targets = torch.cat(all_targets).long().numpy()

    per_class_iou = []
    for c in range(cfg.num_classes):
        pc = (preds == c).astype(int)
        tc = (targets == c).astype(int)
        inter = (pc & tc).sum()
        union = (pc | tc).sum()
        per_class_iou.append(inter / max(union, 1))

    per_class_f1 = []
    for c in range(1, cfg.num_classes):
        pc = (preds == c).astype(int)
        tc = (targets == c).astype(int)
        per_class_f1.append(f1_score(tc, pc, zero_division=0))

    pred_bin = (preds > 0).astype(int)
    target_bin = (targets > 0).astype(int)

    return {
        'mIoU': float(np.mean(per_class_iou)),
        'mIoU_fg': float(np.mean(per_class_iou[1:])),
        'MacroF1': float(np.mean(per_class_f1)),
        'F1': float(f1_score(target_bin, pred_bin, zero_division=0)),
        'Precision': float(precision_score(target_bin, pred_bin, zero_division=0)),
        'Recall': float(recall_score(target_bin, pred_bin, zero_division=0)),
        'PixelAcc': float((preds == targets).mean()),
        'PerClassIoU': per_class_iou,
        'PerClassF1': per_class_f1,
    }


def main():
    parser = argparse.ArgumentParser(description='Cross-Dataset Evaluation')
    parser.add_argument('--ckpt_mixedpcb', type=str, default='p2net_full_best.pt',
                        help='P2-Net checkpoint trained on MixedPCB')
    parser.add_argument('--ckpt_deeppcb', type=str, default='deeppcb_full_best.pt',
                        help='P2-Net checkpoint trained on DeepPCB')
    parser.add_argument('--deeppcb_root', type=str,
                        default=r'D:\DeepPCB-master\DeepPCB-master\PCBData')
    parser.add_argument('--no_fusion', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_fusion = not args.no_fusion

    print(f"Cross-Dataset Generalisation Evaluation")
    print(f"Device: {device}\n")

    # ── Build loaders ──
    # MixedPCB val (used as test since test set has no labels)
    _, mixedpcb_loader, _, mixedpcb_ds = create_dataloaders(augment=False)
    print(f"MixedPCB val: {len(mixedpcb_ds)} samples")

    # DeepPCB test
    _, _, deepcb_loader, _, _, deepcb_ds, _, _, deepcb_grp = \
        create_deeppcb_split(data_root=args.deeppcb_root, target_size=cfg.image_size,
                            batch_size=cfg.batch_size)
    print(f"DeepPCB test: {len(deepcb_ds)} samples (groups {deepcb_grp})")

    results = {}

    # ── 1. MixedPCB-trained P2-Net on MixedPCB (in-distribution) ──
    if os.path.exists(args.ckpt_mixedpcb):
        print(f"\n{'='*60}")
        print(f"  MixedPCB → MixedPCB (in-distribution)")
        print(f"{'='*60}")
        model = P2NetEval(ablation='full').to(device)
        model.load_state_dict(torch.load(args.ckpt_mixedpcb, map_location=device))
        r = evaluate_seg(model, mixedpcb_loader, device, use_fusion=use_fusion)
        results['MixedPCB→MixedPCB'] = r
        print(f"  mIoU={r['mIoU']:.4f}  F1={r['F1']:.4f}  Precision={r['Precision']:.4f}  Recall={r['Recall']:.4f}")

    # ── 2. MixedPCB-trained P2-Net on DeepPCB (cross-dataset) ──
    if os.path.exists(args.ckpt_mixedpcb):
        print(f"\n{'='*60}")
        print(f"  MixedPCB → DeepPCB (cross-dataset)")
        print(f"{'='*60}")
        model = P2NetEval(ablation='full').to(device)
        model.load_state_dict(torch.load(args.ckpt_mixedpcb, map_location=device))
        r = evaluate_seg(model, deepcb_loader, device, use_fusion=use_fusion)
        results['MixedPCB→DeepPCB'] = r
        print(f"  mIoU={r['mIoU']:.4f}  F1={r['F1']:.4f}  Precision={r['Precision']:.4f}  Recall={r['Recall']:.4f}")

    # ── 3. DeepPCB-trained P2-Net on DeepPCB (in-distribution) ──
    if os.path.exists(args.ckpt_deeppcb):
        print(f"\n{'='*60}")
        print(f"  DeepPCB → DeepPCB (in-distribution)")
        print(f"{'='*60}")
        model = P2NetEval(ablation='full').to(device)
        model.load_state_dict(torch.load(args.ckpt_deeppcb, map_location=device))
        r = evaluate_seg(model, deepcb_loader, device, use_fusion=use_fusion)
        results['DeepPCB→DeepPCB'] = r
        print(f"  mIoU={r['mIoU']:.4f}  F1={r['F1']:.4f}  Precision={r['Precision']:.4f}  Recall={r['Recall']:.4f}")

    # ── 4. DeepPCB-trained P2-Net on MixedPCB (cross-dataset) ──
    if os.path.exists(args.ckpt_deeppcb):
        print(f"\n{'='*60}")
        print(f"  DeepPCB → MixedPCB (cross-dataset)")
        print(f"{'='*60}")
        model = P2NetEval(ablation='full').to(device)
        model.load_state_dict(torch.load(args.ckpt_deeppcb, map_location=device))
        r = evaluate_seg(model, mixedpcb_loader, device, use_fusion=use_fusion)
        results['DeepPCB→MixedPCB'] = r
        print(f"  mIoU={r['mIoU']:.4f}  F1={r['F1']:.4f}  Precision={r['Precision']:.4f}  Recall={r['Recall']:.4f}")

    # ── Summary table ──
    if len(results) >= 2:
        print(f"\n{'='*75}")
        print(f"  CROSS-DATASET SUMMARY")
        print(f"{'='*75}")
        header = f"{'Transfer':<25} {'mIoU':>7} {'F1':>7} {'Prec':>7} {'Recall':>7}  {'mIoU_fg':>8}"
        print(header)
        print('-' * 70)
        for name in ['MixedPCB→MixedPCB', 'MixedPCB→DeepPCB', 'DeepPCB→DeepPCB', 'DeepPCB→MixedPCB']:
            if name in results:
                r = results[name]
                print(f"{name:<25} {r['mIoU']:>7.4f} {r['F1']:>7.4f} {r['Precision']:>7.4f} {r['Recall']:>7.4f}  {r['mIoU_fg']:>8.4f}")

        # Cross-dataset drop
        print(f"\n  Cross-dataset degradation:")
        for src, tgt in [('MixedPCB→MixedPCB', 'MixedPCB→DeepPCB'),
                          ('DeepPCB→DeepPCB', 'DeepPCB→MixedPCB')]:
            if src in results and tgt in results:
                drop = results[src]['mIoU_fg'] - results[tgt]['mIoU_fg']
                print(f"    {src.split('→')[0]}: {drop:+.4f} mIoU_fg drop on {tgt.split('→')[1]}")

    print(f"\n{'='*75}")


if __name__ == '__main__':
    main()
