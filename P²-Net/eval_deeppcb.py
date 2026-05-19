"""DeepPCB evaluation: multi-class segmentation metrics + anomaly detection.

Evaluates P2-Net and/or SOTA baselines on DeepPCB test set.
Reports per-class IoU/F1, per-group metrics (cross-layout), and anomaly map stats.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os, argparse
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
sys.path.insert(0, os.getcwd())

from config import cfg
from dataset_deeppcb import create_deeppcb_split

# ── P2-Net model ──
from stages.stage1_paper_gen import Stage1_PaperGen
from stages.stage2_encoding import Stage2_Encoding
from stages.stage3_front_transformer import Stage3_FrontTransformer
from stages.stage4_cross_attention import Stage4_CrossAttentionBottleneck
from stages.stage5_rear_transformer import Stage5_RearTransformer
from stages.stage6_offset_decoder import Stage6_OffsetDecoder
from stages.stage7_anomaly_map import Stage7_AnomalyMap
from stages.token_to_image import TokenToImage
from seg_head import DirectSegHead


class P2NetEval(nn.Module):
    """P2-Net for evaluation (same arch as train_deeppcb.py)."""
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
            self.seg_head = DirectSegHead(in_ch=3, base_ch=cfg.seg_base_ch, out_ch=cfg.num_classes)
        elif ablation == 'no_cross':
            self.bridge = TokenToImage(embed_dim=cfg.dim, img_size=cfg.image_size,
                                       patch_size=cfg.patch_size)
            self.seg_head = DirectSegHead(in_ch=3, base_ch=cfg.seg_base_ch, out_ch=cfg.num_classes)

    def forward(self, x):
        papers = self.stage1(x)
        tokens = self.stage2(papers)
        tokens = self.stage3(tokens)
        if self.ablation == 'full':
            tokens = self.stage4(tokens)
            tokens = self.stage5(tokens)
            offset = self.stage6(tokens, papers)
            anomaly = self.stage7(papers, offset)
            seg_logits = self.seg_head(papers)
            return anomaly, offset, seg_logits
        elif self.ablation == 'no_stage4':
            tokens = self.stage5(tokens)
            offset = self.stage6(tokens, papers)
            anomaly = self.stage7(papers, offset)
            seg_logits = self.seg_head(papers)
            return anomaly, offset, seg_logits
        elif self.ablation == 'no_cross':
            img = self.bridge(tokens)
            seg_logits = self.seg_head(img)
            return None, None, seg_logits


def offset_fusion(logits, offset, alpha=0.1):
    """Blend offset magnitude into seg logits as edge-weight."""
    offset_mag = offset[:, :, 0] ** 2 + offset[:, :, 1] ** 2
    offset_mag = torch.sqrt(offset_mag + 1e-6).mean(dim=1)
    edge = torch.tanh(offset_mag / offset_mag.std().clamp(min=1e-6))
    probs = F.softmax(logits, dim=1)
    bonus = alpha * edge.unsqueeze(1) * probs
    return logits + bonus


def evaluate_p2net(model, loader, device, use_fusion=True):
    """Evaluate P2-Net on DeepPCB. Returns per-class and global metrics."""
    model.eval()
    all_preds, all_targets = [], []
    all_anomaly, all_defect = [], []

    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device).float() / 127.5 - 1.0
            class_mask = batch['class_mask'].to(device)
            mask_binary = batch['mask_binary'].to(device)

            anomaly, offset, seg_logits = model(images)

            if use_fusion and offset is not None:
                seg_logits = offset_fusion(seg_logits, offset, alpha=cfg.offset_fusion_alpha)

            pred = seg_logits.argmax(dim=1)
            all_preds.append(pred.cpu().flatten())
            all_targets.append(class_mask.cpu().flatten())

            if anomaly is not None:
                anom = anomaly.mean(dim=1)
                all_anomaly.append(anom.cpu().flatten())
                all_defect.append((class_mask > 0).cpu().flatten())

    preds = torch.cat(all_preds).long().numpy()
    targets = torch.cat(all_targets).long().numpy()

    # Per-class IoU and F1
    per_class_iou = []
    per_class_f1 = []
    for c in range(cfg.num_classes):
        pred_c = (preds == c)
        target_c = (targets == c)
        intersection = (pred_c & target_c).sum()
        union = (pred_c | target_c).sum()
        iou = intersection / max(union, 1)
        per_class_iou.append(iou)
        if c > 0:
            f1 = f1_score(target_c.astype(int), pred_c.astype(int), zero_division=0)
            per_class_f1.append(f1)

    miou_all = np.mean(per_class_iou)
    miou_fg = np.mean(per_class_iou[1:])
    macro_f1 = np.mean(per_class_f1)

    # Global binary metrics
    pred_bin = (preds > 0).astype(int)
    target_bin = (targets > 0).astype(int)
    global_f1 = f1_score(target_bin, pred_bin, zero_division=0)
    global_precision = precision_score(target_bin, pred_bin, zero_division=0)
    global_recall = recall_score(target_bin, pred_bin, zero_division=0)
    pixel_acc = (preds == targets).mean()

    # Anomaly stats
    anom_stats = {}
    if all_anomaly:
        flat_anom = torch.cat(all_anomaly).numpy()
        flat_defect = torch.cat(all_defect).numpy()
        anom_stats['anom_bg'] = float(flat_anom[flat_defect == 0].mean())
        anom_stats['anom_defect'] = float(flat_anom[flat_defect == 1].mean())

    return {
        'mIoU': float(miou_all), 'mIoU_fg': float(miou_fg),
        'MacroF1': float(macro_f1), 'PixelAcc': float(pixel_acc),
        'F1': float(global_f1), 'Precision': float(global_precision),
        'Recall': float(global_recall),
        'PerClassIoU': per_class_iou, 'PerClassF1': per_class_f1,
        **anom_stats,
    }


def evaluate_baseline(model, loader, device, arch='segformer'):
    """Evaluate a segmentation-only baseline."""
    model.eval()
    all_preds, all_targets = [], []

    IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device)
            class_mask = batch['class_mask'].to(device)

            if images.dim() == 3:
                images = images.unsqueeze(0)
            if images.max() > 1.1:
                images = images.float() / 255.0

            if arch == 'mask2former':
                images = (images - IMAGENET_MEAN) / IMAGENET_STD
                out = model(images)
                mask_logits = out.masks_queries_logits
                class_logits = out.class_queries_logits
                class_probs = F.softmax(class_logits, dim=-1)
                mask_probs = mask_logits.sigmoid()
                output = torch.einsum('bqc,bqhw->bchw', class_probs, mask_probs)
                output = F.interpolate(output, size=images.shape[-2:], mode='bilinear',
                                       align_corners=False)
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
    parser = argparse.ArgumentParser(description='DeepPCB Evaluation')
    parser.add_argument('--checkpoint', type=str, default='deeppcb_full_best.pt',
                        help='P2-Net checkpoint path')
    parser.add_argument('--ablation', type=str, default='full',
                        choices=['full', 'no_stage4', 'no_cross'])
    parser.add_argument('--baseline', type=str, default=None,
                        choices=['segformer', 'mask2former', 'upernet', 'all', None])
    parser.add_argument('--data_root', type=str,
                        default=r'D:\DeepPCB-master\DeepPCB-master\PCBData')
    parser.add_argument('--no_fusion', action='store_true',
                        help='Disable offset fusion')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"DeepPCB Evaluation")
    print(f"Device: {device}")
    print(f"Data root: {args.data_root}\n")

    # ── Load data ──
    _, _, test_loader, _, _, test_ds, _, _, test_grp = \
        create_deeppcb_split(data_root=args.data_root, target_size=cfg.image_size,
                            batch_size=cfg.batch_size)
    print(f"Test groups: {test_grp}")
    print(f"Test samples: {len(test_ds)}")

    all_results = {}

    # ── Evaluate P2-Net ──
    if os.path.exists(args.checkpoint):
        print(f"\n{'='*65}")
        print(f"  P2-Net ({args.ablation})")
        print(f"{'='*65}")
        model = P2NetEval(ablation=args.ablation).to(device)
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state)
        params = sum(p.numel() for p in model.parameters())
        print(f"Checkpoint: {args.checkpoint}  Params: {params:,}")

        metrics = evaluate_p2net(model, test_loader, device,
                                 use_fusion=not args.no_fusion)
        all_results[f'P2Net_{args.ablation}'] = metrics

        print(f"  mIoU:      {metrics['mIoU']:.4f}")
        print(f"  mIoU_fg:   {metrics['mIoU_fg']:.4f}")
        print(f"  Macro F1:  {metrics['MacroF1']:.4f}")
        print(f"  PixelAcc:  {metrics['PixelAcc']:.4f}")
        print(f"  F1 (bin):  {metrics['F1']:.4f}")
        print(f"  Precision: {metrics['Precision']:.4f}")
        print(f"  Recall:    {metrics['Recall']:.4f}")

        if 'anom_bg' in metrics:
            ratio = metrics['anom_defect'] / max(metrics['anom_bg'], 1e-6)
            print(f"  Anom bg={metrics['anom_bg']:.4f}  defect={metrics['anom_defect']:.4f}  ratio={ratio:.1f}x")

        print(f"\n  {'Class':<20} {'IoU':>7} {'F1':>7}")
        for c in range(1, cfg.num_classes):
            print(f"  {cfg.class_names[c]:<20} {metrics['PerClassIoU'][c]:>7.4f} {metrics['PerClassF1'][c-1]:>7.4f}")
    else:
        print(f"\n[P2-Net checkpoint not found: {args.checkpoint}]")

    # ── Evaluate SOTA baselines ──
    if args.baseline:
        baselines = ['segformer', 'mask2former', 'upernet'] if args.baseline == 'all' else [args.baseline]
        for bl in baselines:
            encoders = {'segformer': 'mit_b2', 'mask2former': 'swin_tiny', 'upernet': 'resnet50'}
            encoder = encoders.get(bl, 'resnet34')
            ckpt_path = f'baseline_{bl}_deeppcb_{encoder}_best.pt'
            if not os.path.exists(ckpt_path):
                print(f"\n[Baseline checkpoint not found: {ckpt_path}]")
                continue

            try:
                from train_baselines import build_model
                model = build_model(bl, encoder=encoder, num_classes=cfg.num_classes,
                                    pretrained=False).to(device)
                state = torch.load(ckpt_path, map_location=device)
                model.load_state_dict(state)
            except Exception as e:
                print(f"\n[Failed to load {bl}: {e}]")
                continue

            metrics = evaluate_baseline(model, test_loader, device, arch=bl)
            all_results[f'Baseline_{bl}'] = metrics

            print(f"\n  Baseline ({bl}): mIoU={metrics['mIoU']:.4f}  MacroF1={metrics['MacroF1']:.4f}  F1={metrics['F1']:.4f}")

    # ── Comparison table ──
    if len(all_results) >= 2:
        print(f"\n{'='*65}")
        print(f"  COMPARISON")
        print(f"{'='*65}")
        header = f"{'Method':<22} {'mIoU':>7} {'F1':>7} {'Prec':>7} {'Recall':>7}"
        print(header)
        print('-' * 55)
        for name, m in all_results.items():
            print(f"{name:<22} {m['mIoU']:>7.4f} {m['F1']:>7.4f} {m['Precision']:>7.4f} {m['Recall']:>7.4f}")
        print('=' * 65)


if __name__ == '__main__':
    main()
