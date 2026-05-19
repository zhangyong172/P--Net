"""Mixed PCB defect dataset — YOLO-format labels, multi-class pixel masks, resize."""
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.io import read_file, decode_jpeg
from torchvision.transforms.functional import resize as tv_resize


class PcbDefectDataset(Dataset):
    """Reads images and YOLO-format labels, generates multi-class pixel masks.

    Label format (single line, space-separated):
        class xc yc w h [class xc yc w h ...]
    All coordinates are normalised [0, 1] relative to image width/height.
    YOLO class 0-5 -> class_mask 1-6 (0 = background).

    Each item returns:
        image      : FloatTensor (3, H, W)     pixel range [0, 255]
        mask_binary: FloatTensor (3, H, W)     binary, same mask repeated across 3 papers
        class_mask : LongTensor  (H, W)         class IDs 0=bg, 1..6=defect
    """

    def __init__(self, image_dir: str, label_dir: str, target_size: int = 320, augment: bool = True,
                 holdout_class: int = -1):
        self.target_size = target_size
        self.augment = augment
        self.holdout_class = holdout_class  # class ID to mask as background, -1 = none

        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        self.image_files = sorted([
            f for f in os.listdir(image_dir)
            if os.path.splitext(f)[1].lower() in exts
        ])
        self.image_dir = image_dir
        self.label_dir = label_dir

        # Pre-cache all labels at init time
        self._label_cache = {}
        for f in self.image_files:
            base = os.path.splitext(f)[0]
            label_path = os.path.join(label_dir, base + '.txt')
            if os.path.exists(label_path):
                self._label_cache[f] = self._parse_label(label_path)
            else:
                self._label_cache[f] = None

    def __len__(self):
        return len(self.image_files)

    def _parse_label(self, label_path):
        """Parse YOLO label file once at init → class_mask."""
        class_mask = torch.zeros(self.target_size, self.target_size, dtype=torch.long)
        raw = open(label_path, 'r').read().strip()
        if raw:
            values = list(map(float, raw.split()))
            num_boxes = len(values) // 5
            for i in range(num_boxes):
                cls_id = int(values[i * 5])
                xc = values[i * 5 + 1]
                yc = values[i * 5 + 2]
                w = values[i * 5 + 3]
                h = values[i * 5 + 4]
                x1 = int((xc - w / 2) * self.target_size)
                y1 = int((yc - h / 2) * self.target_size)
                x2 = int((xc + w / 2) * self.target_size)
                y2 = int((yc + h / 2) * self.target_size)
                x1 = max(0, min(x1, self.target_size - 1))
                y1 = max(0, min(y1, self.target_size - 1))
                x2 = max(0, min(x2, self.target_size - 1))
                y2 = max(0, min(y2, self.target_size - 1))
                if x2 > x1 and y2 > y1:
                    class_mask[y1:y2 + 1, x1:x2 + 1] = cls_id + 1
        return class_mask

    def __getitem__(self, idx):
        img_name = self.image_files[idx]

        # ── Load image with torchvision (faster than PIL) ──
        img_path = os.path.join(self.image_dir, img_name)
        data = read_file(img_path)
        img_tensor = decode_jpeg(data, device='cpu')
        if img_tensor.shape[0] == 1:
            img_tensor = img_tensor.expand(3, -1, -1).clone()
        img_tensor = tv_resize(img_tensor, [self.target_size, self.target_size])
        img_tensor = img_tensor.float().contiguous()

        # ── Labels from cache ──
        cached = self._label_cache[img_name]
        if cached is not None:
            class_mask = cached.clone()
        else:
            class_mask = torch.zeros(self.target_size, self.target_size, dtype=torch.long)

        # ── Holdout: mask held-out class as background ──
        if self.holdout_class > 0:
            class_mask[class_mask == self.holdout_class] = 0

        # Binary mask (3-channel) for offset-path losses
        mask_binary = (class_mask > 0).float().unsqueeze(0).repeat(3, 1, 1)

        # ── Data augmentation (train only) ──
        if self.augment:
            # Stack image + binary mask; class_mask handled separately (integer)
            stacked = torch.cat([img_tensor, mask_binary], dim=0)  # (6, H, W)
            if torch.rand(1).item() < 0.5:
                stacked = torch.flip(stacked, [-1])
                class_mask = torch.flip(class_mask, [-1])
            if torch.rand(1).item() < 0.5:
                stacked = torch.flip(stacked, [-2])
                class_mask = torch.flip(class_mask, [-2])
            img_tensor = stacked[:3]
            mask_binary = stacked[3:]
            # Mild color jitter on image only
            img_tensor = img_tensor * (0.85 + 0.3 * torch.rand(1).item())
            img_tensor = img_tensor + 5.0 * torch.randn(1).item()
            img_tensor = img_tensor.clamp(0, 255)

        return {'image': img_tensor, 'mask_binary': mask_binary, 'class_mask': class_mask}
