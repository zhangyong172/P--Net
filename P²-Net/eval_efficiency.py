"""Efficiency analysis: Params, FLOPs, FPS for P2-Net and SOTA baselines."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import time, sys, os
import numpy as np
sys.path.insert(0, os.getcwd())

from config import cfg
from thop import profile

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ── Model builders ──
def build_p2net(ablation='full'):
    from eval_deeppcb import P2NetEval
    ckpt_map = {
        'full': 'deeppcb_full_best.pt',
        'no_stage4': 'deeppcb_no_stage4_best.pt',
        'no_cross': 'deeppcb_no_cross_best.pt',
    }
    model = P2NetEval(ablation=ablation).cuda()
    if os.path.exists(ckpt_map[ablation]):
        model.load_state_dict(torch.load(ckpt_map[ablation], map_location='cuda'))
    model.eval()
    return model


def build_baseline(arch, encoder):
    from train_baselines import build_model
    tag = f'baseline_{arch}_deeppcb_{encoder}_best.pt'
    if not os.path.exists(tag):
        return None
    model = build_model(arch, encoder=encoder, num_classes=cfg.num_classes,
                        pretrained=False).cuda()
    model.load_state_dict(torch.load(tag, map_location='cuda'))
    model.eval()
    return model


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def measure_flops(model, arch, input_shape=(1, 3, 320, 320)):
    x = torch.randn(*input_shape).cuda()
    if arch == 'mask2former':
        x = (x - IMAGENET_MEAN.cuda()) / IMAGENET_STD.cuda()
    flops, params = profile(model, inputs=(x,), verbose=False)
    return flops / 1e9


def mask2former_infer(model, x):
    out = model(x)
    mask_logits = out.masks_queries_logits
    class_logits = out.class_queries_logits
    class_probs = F.softmax(class_logits, dim=-1)
    mask_probs = mask_logits.sigmoid()
    output = torch.einsum('bqc,bqhw->bchw', class_probs, mask_probs)
    return F.interpolate(output, size=x.shape[-2:], mode='bilinear',
                         align_corners=False)


def measure_fps(model, arch, input_shape=(1, 3, 320, 320), warmup=20, runs=200):
    x = torch.randn(*input_shape).cuda()
    if arch == 'mask2former':
        x = (x - IMAGENET_MEAN.cuda()) / IMAGENET_STD.cuda()
    with torch.no_grad():
        for _ in range(warmup):
            if arch == 'mask2former':
                _ = mask2former_infer(model, x)
            else:
                _ = model(x)
            if isinstance(_, dict):
                pass
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(runs):
            if arch == 'mask2former':
                _ = mask2former_infer(model, x)
            else:
                _ = model(x)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return runs / elapsed


def main():
    device = torch.device('cuda')
    print(f"Efficiency Analysis (batch_size=1, input=320x320)\n")

    models = {}

    # P2-Net variants
    for abl in ['full', 'no_stage4', 'no_cross']:
        try:
            models[(f'P2Net_{abl}', 'p2net')] = build_p2net(abl)
        except Exception as e:
            print(f"  [Skip P2Net_{abl}: {e}]")

    # SOTA baselines
    baseline_configs = [
        ('segformer', 'mit_b2'),
        ('mask2former', 'swin_tiny'),
        ('upernet', 'resnet50'),
    ]
    for arch, enc in baseline_configs:
        m = build_baseline(arch, enc)
        if m is not None:
            models[(arch, arch)] = m

    print(f"{'Model':<20} {'Params(M)':>10} {'GFLOPs':>10} {'FPS':>10} {'MS/img':>10}")
    print('-' * 65)

    for (name, arch), model in models.items():
        try:
            params = count_params(model) / 1e6
            flops = measure_flops(model, arch)
            fps = measure_fps(model, arch)
            ms = 1000.0 / fps
            print(f"{name:<20} {params:>10.2f} {flops:>10.2f} {fps:>10.1f} {ms:>10.2f}")
        except Exception as e:
            print(f"{name:<20} [error: {e}]")

    print('\nDone.')


if __name__ == '__main__':
    main()
