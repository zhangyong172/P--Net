"""P2-Net visualization: offset fields, anomaly maps, segmentation.
Generates paper-quality figures for CV/industrial-defect papers.
"""
import torch
import torch.nn.functional as F
import sys, os, argparse
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
sys.path.insert(0, os.getcwd())

from config import cfg
from train_deeppcb import P2Net
from dataset_deeppcb import create_deeppcb_split
from data_loader import create_dataloaders


# ── Color maps ──
DEFECT_COLORS = np.array([
    [0, 0, 0],        # 0 background - black
    [255, 50, 50],    # 1 missing_hole - red
    [50, 255, 50],    # 2 mouse_bite - green
    [50, 50, 255],    # 3 open_circuit - blue
    [255, 255, 50],   # 4 short - yellow
    [255, 50, 255],   # 5 spur - magenta
    [50, 255, 255],   # 6 spurious_copper - cyan
], dtype=np.uint8)

ANOMALY_CMAP = plt.cm.hot


def load_model(ckpt_path, device):
    model = P2Net(cfg, ablation='full').to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model


def draw_offset_field(ax, offset_paper, step=8, scale=1.0, color='cyan', alpha=0.7):
    """Draw offset vectors as a quiver plot on given axis.
    offset_paper: (2, H, W) — dx, dy for one paper (numpy or torch).
    """
    if hasattr(offset_paper, 'cpu'):
        offset_paper = offset_paper.cpu().numpy()
    dx, dy = offset_paper[0], offset_paper[1]
    H, W = dx.shape
    y, x = np.mgrid[0:H:step, 0:W:step]
    u = dx[::step, ::step]
    v = dy[::step, ::step]
    mag = np.sqrt(u**2 + v**2 + 1e-6)
    u = u / mag * scale
    v = v / mag * scale
    ax.quiver(x, y, u, -v, angles='xy', scale_units='xy', scale=1,
              color=color, alpha=alpha, width=0.003, headwidth=3)


def visualize_sample(model, batch, device, save_path, title_prefix=''):
    """Generate composite visualization for a single sample."""
    images = batch['image'].to(device).float() / 127.5 - 1.0
    class_mask = batch['class_mask'].to(device)

    with torch.no_grad():
        anomaly, offset, seg_logits = model(images)
        pred = seg_logits.argmax(dim=1)

    # Take first sample in batch
    img = (images[0].cpu() * 0.5 + 0.5).clamp(0, 1)  # [-1,1] -> [0,1]
    img_np = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

    gt = class_mask[0].cpu().numpy().astype(np.int32)
    pr = pred[0].cpu().numpy().astype(np.int32)

    # Anomaly map: average across papers
    anom = anomaly[0].mean(dim=0).cpu().numpy()

    # Offset: 3 papers x 2 directions
    offset_np = offset[0].cpu().numpy()  # (3, 2, H, W)

    # ── Plot ──
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle(f'{title_prefix}P2-Net Visualization', fontsize=14, fontweight='bold')

    # Row 1: Image, GT, SegHead pred, Anomaly
    axes[0, 0].imshow(img_np)
    axes[0, 0].set_title('Input Image')
    axes[0, 0].axis('off')

    # GT color map
    gt_rgb = DEFECT_COLORS[gt]
    axes[0, 1].imshow(gt_rgb)
    axes[0, 1].set_title('Ground Truth')
    axes[0, 1].axis('off')

    pr_rgb = DEFECT_COLORS[pr]
    axes[0, 2].imshow(pr_rgb)
    axes[0, 2].set_title(f'SegHead Prediction')
    axes[0, 2].axis('off')

    im_anom = axes[0, 3].imshow(anom, cmap=ANOMALY_CMAP, interpolation='bilinear')
    axes[0, 3].set_title(f'Anomaly Map (max={anom.max():.3f})')
    axes[0, 3].axis('off')
    plt.colorbar(im_anom, ax=axes[0, 3], fraction=0.046)

    # Row 2: Offset fields per paper + overlay
    paper_names = ['Paper 0 (gray/diff)', 'Paper 1 (dx)', 'Paper 2 (dy)']
    for p in range(3):
        ax = axes[1, p]
        ax.imshow(img_np, alpha=0.6)
        ax.imshow(anom, cmap=ANOMALY_CMAP, alpha=0.3, interpolation='bilinear')
        draw_offset_field(ax, offset_np[p], step=12, scale=0.8)
        ax.set_title(f'{paper_names[p]}')
        ax.axis('off')

    # Offset magnitude overlay
    offset_mag = np.sqrt(offset_np[:, 0]**2 + offset_np[:, 1]**2).mean(axis=0)
    axes[1, 3].imshow(img_np, alpha=0.5)
    im_mag = axes[1, 3].imshow(offset_mag, cmap='viridis', alpha=0.7, interpolation='bilinear')
    draw_offset_field(axes[1, 3], offset_np.mean(axis=0), step=12, scale=0.8, color='white')
    axes[1, 3].set_title(f'Offset Magnitude (max={offset_mag.max():.1f})')
    axes[1, 3].axis('off')
    plt.colorbar(im_mag, ax=axes[1, 3], fraction=0.046)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {save_path}')


def visualize_offset_detail(model, batch, device, save_path):
    """Detailed offset field: 3 papers × 2 directions, compared with anomaly."""
    images = batch['image'].to(device).float() / 127.5 - 1.0
    class_mask = batch['class_mask'].to(device)

    with torch.no_grad():
        anomaly, offset, seg_logits = model(images)
        pred = seg_logits.argmax(dim=1)

    img = (images[0].cpu() * 0.5 + 0.5).clamp(0, 1)
    img_np = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    gt = class_mask[0].cpu().numpy().astype(np.int32)
    pr = pred[0].cpu().numpy().astype(np.int32)
    anom = anomaly[0].mean(dim=0).cpu().numpy()
    offset_np = offset[0].cpu().numpy()

    # Per-paper dx, dy
    fig, axes = plt.subplots(4, 4, figsize=(16, 14))
    fig.suptitle('P2-Net: Offset Field Detail (3 papers)', fontsize=14, fontweight='bold')

    for p in range(3):
        row = p + 1
        axes[row, 0].imshow(offset_np[p, 0], cmap='RdBu_r', vmin=-10, vmax=10)
        axes[row, 0].set_title(f'P{p} dx')
        axes[row, 0].axis('off')

        axes[row, 1].imshow(offset_np[p, 1], cmap='RdBu_r', vmin=-10, vmax=10)
        axes[row, 1].set_title(f'P{p} dy')
        axes[row, 1].axis('off')

        axes[row, 2].imshow(img_np, alpha=0.5)
        draw_offset_field(axes[row, 2], offset_np[p], step=10, scale=1.0)
        axes[row, 2].set_title(f'P{p} vectors')
        axes[row, 2].axis('off')

        offset_mag_p = np.sqrt(offset_np[p, 0]**2 + offset_np[p, 1]**2)
        axes[row, 3].imshow(offset_mag_p, cmap='viridis')
        axes[row, 3].set_title(f'P{p} magnitude')
        axes[row, 3].axis('off')

    # Top row: context
    axes[0, 0].imshow(img_np)
    axes[0, 0].set_title('Input')
    axes[0, 0].axis('off')

    gt_rgb = DEFECT_COLORS[gt]
    axes[0, 1].imshow(gt_rgb)
    axes[0, 1].set_title('Ground Truth')
    axes[0, 1].axis('off')

    pr_rgb = DEFECT_COLORS[pr]
    axes[0, 2].imshow(pr_rgb)
    axes[0, 2].set_title('Prediction')
    axes[0, 2].axis('off')

    axes[0, 3].imshow(anom, cmap=ANOMALY_CMAP)
    axes[0, 3].set_title('Anomaly Map')
    axes[0, 3].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {save_path}')


def main():
    parser = argparse.ArgumentParser(description='P2-Net Visualization')
    parser.add_argument('--ckpt_deeppcb', type=str, default='deeppcb_full_best.pt')
    parser.add_argument('--ckpt_mixedpcb', type=str, default='p2net_full_best.pt')
    parser.add_argument('--dataset', type=str, default='both', choices=['deeppcb', 'mixedpcb', 'both'])
    parser.add_argument('--out_dir', type=str, default='vis_output')
    parser.add_argument('--num_samples', type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.dataset in ('deeppcb', 'both'):
        if not os.path.exists(args.ckpt_deeppcb):
            print(f'[DeepPCB checkpoint not found: {args.ckpt_deeppcb}]')
        else:
            print(f'\n=== DeepPCB Visualization ===')
            model = load_model(args.ckpt_deeppcb, device)
            _, _, test_loader, _, _, _, _, _, _ = create_deeppcb_split(batch_size=1)

            count = 0
            for batch in test_loader:
                if count >= args.num_samples:
                    break
                # Only visualize samples with defects
                if batch['class_mask'].max().item() == 0:
                    continue
                visualize_sample(model, batch, device,
                               f'{args.out_dir}/deeppcb_sample{count+1}.png',
                               'DeepPCB | ')
                visualize_offset_detail(model, batch, device,
                                      f'{args.out_dir}/deeppcb_offset{count+1}.png')
                count += 1

    if args.dataset in ('mixedpcb', 'both'):
        if not os.path.exists(args.ckpt_mixedpcb):
            print(f'[MixedPCB checkpoint not found: {args.ckpt_mixedpcb}]')
        else:
            print(f'\n=== MixedPCB Visualization ===')
            model = load_model(args.ckpt_mixedpcb, device)
            _, val_loader, _, _ = create_dataloaders(augment=False, batch_size=1)

            count = 0
            for batch in val_loader:
                if count >= args.num_samples:
                    break
                if batch['class_mask'].max().item() == 0:
                    continue
                visualize_sample(model, batch, device,
                               f'{args.out_dir}/mixedpcb_sample{count+1}.png',
                               'MixedPCB | ')
                count += 1

    print(f'\nDone. Outputs in: {args.out_dir}/')


if __name__ == '__main__':
    main()
