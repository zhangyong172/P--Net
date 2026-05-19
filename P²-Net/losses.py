"""P2-Net supervised training losses — multi-class segmentation."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SmoothnessLoss(nn.Module):
    """Smoothness loss: penalise offset gradients in non-defect regions only.
    Normalised by non-defect pixel count."""
    def forward(self, offset: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        norm_mask = (1.0 - mask).unsqueeze(2)  # (B, 3, 1, H, W)
        dx = torch.abs(offset[:, :, 0:1, :, 1:] - offset[:, :, 0:1, :, :-1])
        dy = torch.abs(offset[:, :, 1:2, 1:, :] - offset[:, :, 1:2, :-1, :])
        dx = F.pad(dx, (1, 0, 0, 0))
        dy = F.pad(dy, (0, 0, 1, 0))
        grad_mag = dx + dy
        loss = (grad_mag * norm_mask).sum() / (norm_mask.sum() + 1e-8)
        return loss


class MagnitudeLoss(nn.Module):
    """Magnitude loss: encourage moderate offset magnitude in defect regions.

    Uses tanh saturation so the reward flattens above ``sat_target`` pixels,
    preventing offsets from growing without bound.
    Normalised by defect pixel count.
    """
    def __init__(self, sat_target: float = 10.0):
        super().__init__()
        self.sat_target = sat_target

    def forward(self, offset: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        defect_mask = mask.unsqueeze(2)  # (B, 3, 1, H, W)
        offset_sq = offset[:, :, 0:1] ** 2 + offset[:, :, 1:2] ** 2
        offset_mag = torch.sqrt(offset_sq + 1e-6)
        # tanh saturation: full gradient for 0→sat_target, diminished beyond
        saturated = self.sat_target * torch.tanh(offset_mag / self.sat_target)
        loss = - (saturated * defect_mask).sum() / (defect_mask.sum() + 1e-8)
        return loss


class BackgroundOffsetLoss(nn.Module):
    """Penalise offset magnitude in non-defect regions only.
    Normalised by non-defect pixel count."""
    def forward(self, offset: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bg_mask = (1.0 - mask).unsqueeze(2)  # (B, 3, 1, H, W)
        offset_sq = offset[:, :, 0:1] ** 2 + offset[:, :, 1:2] ** 2
        offset_mag = torch.sqrt(offset_sq + 1e-6)
        loss = (offset_mag * bg_mask).sum() / (bg_mask.sum() + 1e-8)
        return loss


class BinarySegLoss(nn.Module):
    """Binary Dice + BCE loss (used for anomaly-map supervision)."""
    def __init__(self, pos_weight=50.0, mode='both'):
        super().__init__()
        assert mode in ('both', 'bce', 'dice')
        self.mode = mode
        if pos_weight is not None:
            self.register_buffer('pos_weight', torch.tensor([pos_weight]))
        else:
            self.pos_weight = None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_flat = pred.reshape(-1)
        target_flat = target.reshape(-1)
        # Dice
        smooth = 1.0
        intersection = (torch.sigmoid(pred_flat) * target_flat).sum()
        union = torch.sigmoid(pred_flat).sum() + target_flat.sum()
        dice_loss = 1.0 - (2.0 * intersection + smooth) / (union + smooth)
        # BCE
        bce_loss = F.binary_cross_entropy_with_logits(
            pred_flat, target_flat, pos_weight=self.pos_weight)

        if self.mode == 'bce':
            return bce_loss
        elif self.mode == 'dice':
            return dice_loss
        return bce_loss + dice_loss


class MultiClassDiceLoss(nn.Module):
    """Multi-class Dice loss (excluding background class 0)."""
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred: (B, C, H, W) softmax probs, target: (B, H, W) LongTensor
        num_classes = pred.shape[1]
        dice_sum = 0.0
        count = 0
        for c in range(1, num_classes):  # skip background
            pred_c = pred[:, c]
            target_c = (target == c).float()
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            dice = (2.0 * intersection + 1.0) / (union + 1.0)
            if target_c.sum() > 0:
                dice_sum += dice
                count += 1
        if count == 0:
            return torch.tensor(0.0, device=pred.device)
        return 1.0 - dice_sum / count


class FocalLoss(nn.Module):
    """Focal Loss: -(1 - p_t)^gamma * log(p_t). Numerically stable via softmax."""
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        if alpha is not None:
            self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float))
        else:
            self.alpha = None

    def forward(self, logits, target):
        log_p = F.log_softmax(logits, dim=1)  # (B, C, H, W)
        log_pt = log_p.gather(1, target.unsqueeze(1)).squeeze(1)  # (B, H, W)
        pt = log_pt.exp()
        focal_weight = (1 - pt) ** self.gamma
        if self.alpha is not None:
            alpha_t = self.alpha[target]
            focal = -alpha_t * focal_weight * log_pt
        else:
            focal = -focal_weight * log_pt
        return focal.mean()


class MultiClassSegLoss(nn.Module):
    """Multi-class segmentation loss = CrossEntropy/Focal + multi-class Dice."""
    def __init__(self, ce_weight=1.0, dice_weight=1.0, focal_gamma=2.0):
        super().__init__()
        self.dice = MultiClassDiceLoss()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.focal_gamma = focal_gamma
        if focal_gamma > 0:
            self.focal = FocalLoss(gamma=focal_gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.focal_gamma > 0:
            ce_loss = self.focal(logits, target)
        else:
            ce_loss = F.cross_entropy(logits, target)
        probs = F.softmax(logits, dim=1)
        dice_loss = self.dice(probs, target)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


class TotalLoss(nn.Module):
    """Combined loss: multi-class direct seg (primary) + binary offset/anomaly (auxiliary)."""
    def __init__(self, lambda_smooth=1.0, lambda_mag=1.0, lambda_seg=0.3,
                 lambda_seg_direct=1.0, lambda_cap=0.05, lambda_bg=0.1,
                 mag_sat=5.0, cap_threshold=12.0, focal_gamma=2.0,
                 binary_seg_mode='both'):
        super().__init__()
        self.smooth_loss = SmoothnessLoss()
        self.mag_loss = MagnitudeLoss(sat_target=mag_sat)
        self.bg_loss = BackgroundOffsetLoss()
        self.seg_loss = BinarySegLoss(pos_weight=50.0, mode=binary_seg_mode)
        self.seg_direct_loss = MultiClassSegLoss(focal_gamma=focal_gamma)
        self.lambda_smooth = lambda_smooth
        self.lambda_mag = lambda_mag
        self.lambda_bg = lambda_bg
        self.lambda_seg = lambda_seg
        self.lambda_seg_direct = lambda_seg_direct
        self.lambda_cap = lambda_cap
        self.cap_threshold = cap_threshold

    def forward(self, offset: torch.Tensor, anomaly: torch.Tensor,
                seg_logits: torch.Tensor, mask_binary: torch.Tensor,
                class_mask: torch.Tensor) -> dict:
        L_smooth = self.smooth_loss(offset, mask_binary)
        L_mag = self.mag_loss(offset, mask_binary)
        L_bg = self.bg_loss(offset, mask_binary)
        L_seg = self.seg_loss(anomaly, mask_binary)
        L_seg_dir = self.seg_direct_loss(seg_logits, class_mask)

        offset_sq = offset[:, :, 0:1] ** 2 + offset[:, :, 1:2] ** 2
        offset_mag = torch.sqrt(offset_sq + 1e-6)
        L_cap = F.relu(offset_mag - self.cap_threshold).mean()

        total = (self.lambda_smooth * L_smooth +
                 self.lambda_mag * L_mag +
                 self.lambda_bg * L_bg +
                 self.lambda_seg * L_seg +
                 self.lambda_seg_direct * L_seg_dir +
                 self.lambda_cap * L_cap)

        return {
            'total': total,
            'smooth': L_smooth,
            'magnitude': L_mag,
            'background': L_bg,
            'seg': L_seg,
            'seg_direct': L_seg_dir,
        }
