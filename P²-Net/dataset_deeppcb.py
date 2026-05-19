"""DeepPCB dataset loader.

DeepPCB format:
- groupXXXXX/XXXXX/*_test.jpg  — test image (may contain defects)
- groupXXXXX/XXXXX/*_temp.jpg  — template image (defect-free reference)
- groupXXXXX/XXXXX_not/*.txt   — label files: x1 y1 x2 y2 class

Split by PCB layout group for cross-layout generalisation.
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.io import read_file, decode_jpeg
from torchvision.transforms.functional import resize as tv_resize


class DeepPCBDataset(Dataset):
    """DeepPCB defect segmentation dataset.

    Args:
        groups: list of group names to include (e.g. ['group00041', 'group12000'])
        target_size: resize target
        augment: enable data augmentation
        include_templates: include defect-free template images as normal samples
    """

    def __init__(self, data_root: str, groups: list, target_size: int = 320,
                 augment: bool = True, include_templates: bool = True):
        self.data_root = data_root
        self.target_size = target_size
        self.augment = augment
        self.include_templates = include_templates

        self._samples = []  # list of (img_path, label_path_or_None, is_template)
        self._label_cache = {}  # label_path → (class_mask, mask_bin) pre-parsed
        for grp in groups:
            inner = grp.replace('group', '')
            grp_dir = os.path.join(data_root, grp, inner)
            not_dir = os.path.join(data_root, grp, inner + '_not')
            if not os.path.isdir(grp_dir):
                continue

            for f in sorted(os.listdir(grp_dir)):
                if f.endswith('_test.jpg'):
                    base = f.replace('_test.jpg', '')
                    img_path = os.path.join(grp_dir, f)
                    label_path = os.path.join(not_dir, base + '.txt')
                    if os.path.exists(label_path):
                        self._samples.append((img_path, label_path, False))
                        self._label_cache[label_path] = self._parse_label(label_path)

            if include_templates:
                for f in sorted(os.listdir(grp_dir)):
                    if f.endswith('_temp.jpg'):
                        img_path = os.path.join(grp_dir, f)
                        self._samples.append((img_path, None, True))

    def __len__(self):
        return len(self._samples)

    def _load_image(self, path):
        data = read_file(path)
        img = decode_jpeg(data, device='cpu')  # (C, H, W) uint8, may be 1 or 3 channel
        if img.shape[0] == 1:
            img = img.expand(3, -1, -1).clone()
        img = tv_resize(img, [self.target_size, self.target_size])
        return img.float().contiguous()  # (3, H, W) float32 [0,255]

    def _parse_label(self, path):
        """Parse DeepPCB label once at init: x1 y1 x2 y2 class → class_mask + binary_mask."""
        class_mask = torch.zeros(self.target_size, self.target_size, dtype=torch.long)

        raw = open(path, 'r').read().strip()
        if not raw:
            mask_bin = torch.zeros(3, self.target_size, self.target_size)
            return class_mask, mask_bin

        orig_w, orig_h = 640, 640  # DeepPCB images are 640x640
        scale_x = self.target_size / orig_w
        scale_y = self.target_size / orig_h

        for line in raw.split('\n'):
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            x1, y1, x2, y2, cls = map(int, parts)
            x1 = int(x1 * scale_x)
            y1 = int(y1 * scale_y)
            x2 = int(x2 * scale_x)
            y2 = int(y2 * scale_y)
            x1 = max(0, min(x1, self.target_size - 1))
            y1 = max(0, min(y1, self.target_size - 1))
            x2 = max(0, min(x2, self.target_size - 1))
            y2 = max(0, min(y2, self.target_size - 1))
            if x2 > x1 and y2 > y1:
                class_mask[y1:y2 + 1, x1:x2 + 1] = cls  # 1-6, 0=background

        mask_bin = (class_mask > 0).float().unsqueeze(0).repeat(3, 1, 1)
        return class_mask, mask_bin

    def __getitem__(self, idx):
        img_path, label_path, is_template = self._samples[idx]
        img_tensor = self._load_image(img_path)

        if is_template or label_path is None:
            class_mask = torch.zeros(self.target_size, self.target_size, dtype=torch.long)
            mask_bin = torch.zeros(3, self.target_size, self.target_size)
        else:
            class_mask, mask_bin = self._label_cache[label_path]
            class_mask = class_mask.clone()
            mask_bin = mask_bin.clone()

        # Augmentation
        if self.augment and not is_template:
            stacked = torch.cat([img_tensor, mask_bin], dim=0)
            if torch.rand(1).item() < 0.5:
                stacked = torch.flip(stacked, [-1])
                class_mask = torch.flip(class_mask, [-1])
            if torch.rand(1).item() < 0.5:
                stacked = torch.flip(stacked, [-2])
                class_mask = torch.flip(class_mask, [-2])
            img_tensor = stacked[:3]
            mask_bin = stacked[3:]
            img_tensor = img_tensor * (0.85 + 0.3 * torch.rand(1).item())
            img_tensor = img_tensor + 5.0 * torch.randn(1).item()
            img_tensor = img_tensor.clamp(0, 255)
        elif self.augment:
            if torch.rand(1).item() < 0.5:
                img_tensor = torch.flip(img_tensor, [-1])
            if torch.rand(1).item() < 0.5:
                img_tensor = torch.flip(img_tensor, [-2])
            img_tensor = img_tensor * (0.85 + 0.3 * torch.rand(1).item())
            img_tensor = img_tensor.clamp(0, 255)

        return {
            'image': img_tensor,
            'mask_binary': mask_bin,
            'class_mask': class_mask,
        }


def create_deeppcb_split(data_root='D:\\DeepPCB-master\\DeepPCB-master\\PCBData',
                          target_size=320, batch_size=8):
    """Create train/val/test dataloaders for DeepPCB.

    Split by group: train 7 / val 2 / test 2 groups.
    """
    from torch.utils.data import DataLoader

    all_groups = sorted([
        d for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d))
    ])
    # Ensure deterministic split
    all_groups = sorted(all_groups)

    train_groups = all_groups[:7]
    val_groups = all_groups[7:9]
    test_groups = all_groups[9:11]

    train_ds = DeepPCBDataset(data_root, train_groups, target_size=target_size,
                              augment=True, include_templates=True)
    val_ds = DeepPCBDataset(data_root, val_groups, target_size=target_size,
                            augment=False, include_templates=False)
    test_ds = DeepPCBDataset(data_root, test_groups, target_size=target_size,
                             augment=False, include_templates=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True,
                              persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=2, pin_memory=True, drop_last=False,
                            persistent_workers=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=2, pin_memory=True, drop_last=False,
                             persistent_workers=True)

    return train_loader, val_loader, test_loader, train_ds, val_ds, test_ds, train_groups, val_groups, test_groups
