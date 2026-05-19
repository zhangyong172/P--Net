"""DataLoader factory for PCB defect dataset."""
import os
from torch.utils.data import DataLoader
from dataset import PcbDefectDataset
from config import cfg


def create_dataloaders(batch_size: int = None, target_size: int = None,
                       num_workers: int = 0, augment: bool = True,
                       holdout_class: int = -1):
    """Create train and validation DataLoaders.

    Args:
        batch_size: override config default
        target_size: override config default (image resize target)
        num_workers: number of dataloader workers
        augment: enable data augmentation on training set
        holdout_class: class ID to mask as background (-1 = use all classes)
    """
    bs = batch_size or cfg.batch_size
    size = target_size or cfg.image_size

    train_img = os.path.join(cfg.data_root, 'train', 'images')
    train_lbl = os.path.join(cfg.data_root, 'train', 'labels')
    val_img = os.path.join(cfg.data_root, 'val', 'images')
    val_lbl = os.path.join(cfg.data_root, 'val', 'labels')

    train_ds = PcbDefectDataset(train_img, train_lbl, target_size=size, augment=augment,
                                holdout_class=holdout_class)
    val_ds = PcbDefectDataset(val_img, val_lbl, target_size=size, augment=False,
                              holdout_class=-1)  # val always has all classes for eval

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True,
                              persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                            num_workers=2, pin_memory=True, drop_last=False,
                            persistent_workers=True)

    return train_loader, val_loader, train_ds, val_ds
