"""P²-Net paper visualization — generate all figures for TIP submission."""
import torch
import torch.nn.functional as F
import sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

sys.path.insert(0, os.getcwd())
from config import cfg
from train_supervised import P2Net
from data_loader import create_dataloaders
from train_mvtec_supervised import MVTecCarpetDataset, P2NetMVTec

OUT = 'vis_output'
os.makedirs(OUT, exist_ok=True)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_mixedpcb_model(ablation='full'):
    m = P2Net(cfg, ablation=ablation).to(DEVICE)
    if ablation == 'full':
        ckpt_path = 'weights/p2net_full_best.pt'
    elif ablation == 'no_stage4':
        ckpt_path = 'weights/p2net_no_stage4_best.pt'
    elif ablation == 'no_cross':
        ckpt_path = 'weights/p2net_no_cross_best.pt'
    m.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    m.eval()
    return m


def to_np(tensor):
    if tensor.ndim == 4:
        tensor = tensor[0]
    t = tensor.detach().cpu()
    if t.shape[0] == 3 and t.min() < 0:
        t = (t + 1) / 2
    t = t.clamp(0, 1)
    if t.shape[0] == 3:
        t = t.permute(1, 2, 0)
    return t.numpy()


def save_fig(name):
    path = os.path.join(OUT, name)
    plt.savefig(path, dpi=200, bbox_inches='tight', pad_inches=0.05)
    plt.close()
    print(f"  saved: {path}")


def get_samples(val_ds, count):
    """Get `count` defect samples from val_ds. All PCB images have defects."""
    defects = []
    for i in range(len(val_ds)):
        item = val_ds[i]
        cm = item['class_mask']
        if (cm > 0).any().item():
            defects.append((item['image'], cm))
        if len(defects) >= count:
            break
    return defects


# ═══ Fig 1: Paper Decomposition ═══
def fig_paper_decomposition():
    print("[Fig 1] Paper Decomposition")
    _, _, _, val_ds = create_dataloaders(augment=False)
    samples = get_samples(val_ds, 2)
    model = load_mixedpcb_model('full')

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for row, (img_tensor, cm, label) in enumerate([
        (samples[0][0], samples[0][1], 'Sample A'),
        (samples[1][0], samples[1][1], 'Sample B'),
    ]):
        x = img_tensor.unsqueeze(0).to(DEVICE) * 2 - 1
        with torch.no_grad():
            papers = model.stage1(x)

        axes[row, 0].imshow(to_np(img_tensor))
        axes[row, 0].set_title(f'{label} - Input', fontsize=12)
        axes[row, 0].axis('off')

        for c in range(3):
            axes[row, c + 1].imshow(to_np(papers[:, c:c + 1].repeat(1, 3, 1, 1)), cmap='gray')
            axes[row, c + 1].set_title(f'{label} - Paper {c + 1}', fontsize=12)
            axes[row, c + 1].axis('off')

    fig.suptitle('Paper Decomposition (Stage1)', fontsize=14, y=1.01)
    save_fig('fig1_paper_decomposition.png')


# ═══ Fig 2: Offset Field ═══
def fig_offset_field():
    print("[Fig 2] Offset Field")
    _, _, _, val_ds = create_dataloaders(augment=False)
    defects = get_samples(val_ds, 1)
    img_tensor, class_mask = defects[0]

    model = load_mixedpcb_model('full')
    x = img_tensor.unsqueeze(0).to(DEVICE) * 2 - 1
    with torch.no_grad():
        papers = model.stage1(x)
        tokens = model.stage2(papers)
        tokens = model.stage3(tokens)
        tokens = model.stage4(tokens)
        tokens = model.stage5(tokens)
        offset = model.stage6(tokens, papers)

    img_np = to_np(img_tensor)
    H, W = img_np.shape[:2]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for c in range(3):
        off = offset[0, c].cpu().numpy()
        mag = np.sqrt(off[0] ** 2 + off[1] ** 2)

        ax0 = axes[0, c]
        ax0.imshow(img_np)
        h = ax0.imshow(mag, cmap='hot', alpha=0.6)
        ax0.set_title(f'Offset Magnitude - Paper {c+1}', fontsize=11)
        ax0.axis('off')
        plt.colorbar(h, ax=ax0, fraction=0.046, shrink=0.8)

        ax1 = axes[1, c]
        ax1.imshow(img_np)
        step = 16
        sy, sx = np.mgrid[step // 2:H:step, step // 2:W:step]
        u, v = off[0, sy, sx], off[1, sy, sx]
        ax1.quiver(sx, sy, u, v, color='cyan', scale=80, width=0.003,
                   headwidth=3, headlength=4, alpha=0.8)
        ax1.set_title(f'Offset Direction - Paper {c+1}', fontsize=11)
        ax1.axis('off')

    fig.suptitle('Offset Field (Stage6) - Defect Sample', fontsize=14, y=1.01)
    save_fig('fig2_offset_field.png')


# ═══ Fig 3: Anomaly Map vs Ground Truth ═══
def fig_anomaly_comparison():
    print("[Fig 3] Anomaly Map Comparison")
    _, _, _, val_ds = create_dataloaders(augment=False)
    defects = get_samples(val_ds, 4)
    model = load_mixedpcb_model('full')

    fig, axes = plt.subplots(4, 4, figsize=(14, 14))
    for row, (img_tensor, class_mask) in enumerate(defects):
        x = img_tensor.unsqueeze(0).to(DEVICE) * 2 - 1
        with torch.no_grad():
            anomaly, offset, seg_logits = model(x)

        anom_np = anomaly.mean(dim=1)[0].cpu().numpy()
        thresh = anom_np.mean() + 1.5 * anom_np.std()
        pred = (anom_np > thresh).astype(np.float32)

        axes[row, 0].imshow(to_np(img_tensor))
        axes[row, 0].set_title('Input', fontsize=10)
        axes[row, 0].axis('off')

        axes[row, 1].imshow(class_mask.cpu().numpy(), cmap='Reds')
        axes[row, 1].set_title('Ground Truth', fontsize=10)
        axes[row, 1].axis('off')

        axes[row, 2].imshow(anom_np, cmap='hot')
        axes[row, 2].set_title(f'Anomaly Map', fontsize=10)
        axes[row, 2].axis('off')

        axes[row, 3].imshow(pred, cmap='Reds')
        axes[row, 3].set_title(f'Predicted', fontsize=10)
        axes[row, 3].axis('off')

    fig.suptitle('Anomaly Map vs Ground Truth', fontsize=14, y=1.01)
    save_fig('fig3_anomaly_comparison.png')


# ═══ Fig 4: Cross-Domain MVTec ═══
def fig_cross_domain():
    print("[Fig 4] Cross-Domain MVTec Anomaly Maps")
    CLASSES = ['carpet', 'grid', 'leather', 'tile', 'wood']
    fig, axes = plt.subplots(5, 3, figsize=(10, 16))

    for row, cls in enumerate(CLASSES):
        ds = MVTecCarpetDataset(f'D:/mvtec_detection/{cls}', 'val', cfg.image_size)
        img_tensor, mask = None, None
        for i in range(len(ds)):
            im, m = ds[i]
            if m.sum() > 0:
                img_tensor, mask = im, m
                break

        m = P2NetMVTec(cfg).to(DEVICE)
        m.load_state_dict(torch.load(f'weights/p2net_mvtec_{cls}_best.pt', map_location=DEVICE))
        m.eval()

        x = img_tensor.unsqueeze(0).to(DEVICE) * 2 - 1
        with torch.no_grad():
            anomaly, offset, seg_logits = m(x)
        anom_np = anomaly.mean(dim=1)[0].cpu().numpy()

        axes[row, 0].imshow(to_np(img_tensor))
        axes[row, 0].set_title(f'{cls} - Input', fontsize=10)
        axes[row, 0].axis('off')
        axes[row, 1].imshow(mask.cpu().numpy(), cmap='Reds')
        axes[row, 1].set_title('Ground Truth', fontsize=10)
        axes[row, 1].axis('off')
        axes[row, 2].imshow(anom_np, cmap='hot')
        axes[row, 2].set_title('Anomaly Map', fontsize=10)
        axes[row, 2].axis('off')
        del m

    fig.suptitle('Cross-Domain Anomaly Detection - MVTec AD Textures', fontsize=14, y=1.01)
    save_fig('fig4_cross_domain.png')


# ═══ Fig 5: Ablation Comparison ═══
def fig_ablation():
    print("[Fig 5] Ablation Comparison")
    _, _, _, val_ds = create_dataloaders(augment=False)
    defects = get_samples(val_ds, 2)
    ablations = ['full', 'no_stage4']

    models = {}
    for abl in ablations:
        try:
            models[abl] = load_mixedpcb_model(abl)
        except Exception as e:
            print(f"  skip {abl}: {e}")

    # Also load no_cross for segmentation comparison
    try:
        models['no_cross'] = load_mixedpcb_model('no_cross')
    except Exception:
        pass

    fig, axes = plt.subplots(2, 1 + len(ablations) + 1, figsize=(16, 6))
    for row, (img_tensor, class_mask) in enumerate(defects):
        axes[row, 0].imshow(to_np(img_tensor))
        axes[row, 0].set_title('Input + GT', fontsize=10)
        axes[row, 0].imshow(class_mask.cpu().numpy(), cmap='Reds', alpha=0.3)
        axes[row, 0].axis('off')

        x = img_tensor.unsqueeze(0).to(DEVICE) * 2 - 1
        for col, abl in enumerate(ablations):
            if abl not in models:
                continue
            with torch.no_grad():
                anomaly, _, _ = models[abl](x)
            anom_np = anomaly.mean(dim=1)[0].cpu().numpy()
            axes[row, col + 1].imshow(anom_np, cmap='hot')
            axes[row, col + 1].set_title(f'{abl} - Anomaly', fontsize=10)
            axes[row, col + 1].axis('off')

        # no_cross: show segmentation argmax as "detection" (no anomaly map)
        if 'no_cross' in models:
            with torch.no_grad():
                _, _, seg_logits = models['no_cross'](x)
            seg_pred = seg_logits.argmax(dim=1)[0].cpu().numpy()
            # Binary: 0=bg, >0=defect
            seg_bin = (seg_pred > 0).astype(np.float32)
            axes[row, 3].imshow(seg_bin, cmap='Reds')
            axes[row, 3].set_title('no_cross - SegHead', fontsize=10)
            axes[row, 3].axis('off')

    fig.suptitle('Ablation Study - full/no_stage4 (anomaly) vs no_cross (segmentation)', fontsize=14, y=1.01)
    save_fig('fig5_ablation.png')


# ═══ Fig 6: Feature Distribution ═══
def fig_feature_distribution():
    print("[Fig 6] Feature Distribution")
    _, _, _, val_ds = create_dataloaders(augment=False)
    loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)
    model = load_mixedpcb_model('full')

    normal_mags, defect_mags = [], []
    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(DEVICE) * 2 - 1
            class_mask = batch['class_mask']
            anomaly, offset, seg_logits = model(images)

            off_mag = torch.sqrt(offset[:, :, 0] ** 2 + offset[:, :, 1] ** 2).mean(dim=1)

            defect_region = (class_mask > 0).to(DEVICE)
            normal_region = ~defect_region

            for b in range(images.size(0)):
                nm = off_mag[b][normal_region[b]].cpu().numpy()
                dm = off_mag[b][defect_region[b]].cpu().numpy()
                if len(nm) > 100:
                    normal_mags.append(nm[::10])
                if len(dm) > 10:
                    defect_mags.append(dm)

    normal_all = np.concatenate(normal_mags) if normal_mags else np.array([0.0])
    defect_all = np.concatenate(defect_mags) if defect_mags else np.array([0.0])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, use_log in zip(axes, [False, True]):
        ax.hist(normal_all, bins=100, alpha=0.7, label=f'Normal (mu={normal_all.mean():.3f})',
                color='blue', density=True)
        ax.hist(defect_all, bins=100, alpha=0.7, label=f'Defect (mu={defect_all.mean():.3f})',
                color='red', density=True)
        ax.set_xlabel('Offset Magnitude')
        ax.set_ylabel('Density' + (' (log)' if use_log else ''))
        ax.set_title(f'Offset Magnitude {"(Log Scale)" if use_log else ""}')
        ax.legend()
        ax.set_xlim(0, min(normal_all.max(), 8))
        if use_log:
            ax.set_yscale('log')

    fig.suptitle('Offset Magnitude - Normal vs Defect Regions', fontsize=14, y=1.01)
    save_fig('fig6_feature_distribution.png')


# ═══ Fig 7: Training Dynamics ═══
def fig_training_dynamics():
    print("[Fig 7] Training Dynamics")

    def parse_log(path):
        epochs = {'sm': [], 'bg': [], 'mag': [], 'val': []}
        with open(path) as f:
            for line in f:
                if '===' not in line:
                    continue
                parts = line.split('|')
                for part in parts:
                    part = part.strip()
                    for key in epochs:
                        if part.startswith(f'{key}='):
                            try:
                                val = float(part.split('=')[1].strip())
                                if not np.isnan(val) and not np.isinf(val):
                                    epochs[key].append(val)
                            except Exception:
                                pass
                        elif part.startswith('val='):
                            try:
                                val = float(part.split('=')[1].strip())
                                if not np.isnan(val) and not np.isinf(val):
                                    epochs['val'].append(val)
                            except Exception:
                                pass
        return epochs

    datasets = {
        'Carpet': 'mvtec_carpet_train.log',
        'Grid': 'mvtec_grid_train.log',
        'Leather': 'mvtec_leather_train.log',
        'Tile': 'mvtec_tile_train.log',
        'Wood': 'mvtec_wood_train.log',
    }

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    axes[-1].set_visible(False)

    for ax, (name, log_path) in zip(axes, datasets.items()):
        if not os.path.exists(log_path):
            ax.text(0.5, 0.5, f'{log_path} not found', ha='center', va='center')
            ax.set_title(name)
            continue
        data = parse_log(log_path)
        if not data['bg']:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
            ax.set_title(name)
            continue

        ep = range(1, len(data['bg']) + 1)
        ax.plot(ep, data['bg'], label='bg', linewidth=1)
        ax.plot(ep, data['sm'], label='smooth', linewidth=1, alpha=0.6)
        ax.plot(ep, data['mag'], label='mag', linewidth=1, alpha=0.6, linestyle='--')
        ax.set_title(name, fontsize=11)
        ax.set_xlabel('Epoch')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle('Training Dynamics Across Datasets', fontsize=14, y=1.01)
    save_fig('fig7_training_dynamics.png')


if __name__ == '__main__':
    print("Generating paper figures...")
    fig_paper_decomposition()
    fig_offset_field()
    fig_anomaly_comparison()
    fig_cross_domain()
    fig_ablation()
    fig_feature_distribution()
    fig_training_dynamics()
    print(f"\nDone. All figures saved to {OUT}/")
