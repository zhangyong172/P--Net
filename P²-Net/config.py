"""P2-Net configuration for Mixed PCB dataset training."""
from dataclasses import dataclass


@dataclass
class Config:
    # ── Data ──
    data_root: str = "./data/MixedPCB"
    deeppcb_root: str = "./data/DeepPCB"
    hripcb_root: str = "./data/HRIPCB"
    original_size: int = 640       # raw image resolution
    image_size: int = 320           # resize target (small defects need pixels)
    patch_size: int = 16

    # ── Derived ──
    @property
    def num_patches(self) -> int:
        return self.image_size // self.patch_size          # 20

    @property
    def num_patches_per_paper(self) -> int:
        return self.num_patches ** 2                       # 400

    @property
    def total_tokens(self) -> int:
        return 3 * self.num_patches_per_paper              # 1200

    # ── Model ──
    dim: int = 256
    num_heads: int = 8
    front_layers: int = 4
    rear_layers: int = 4
    window_size: int = 2
    edge_weight: float = 0.3
    sigma: float = 4.0

    # ── Training ──
    random_seed: int = 42           # fixed for reproducibility
    batch_size: int = 8
    epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0

    # ── Loss weights ──
    lambda_smooth: float = 0.1       # auxiliary: offset smoothness
    lambda_mag: float = 0.5          # auxiliary: offset magnitude
    lambda_seg: float = 0.3          # auxiliary: anomaly-map seg
    lambda_seg_direct: float = 1.0   # primary: direct seg head
    lambda_cap: float = 0.05
    lambda_bg: float = 0.2           # NEW: penalise offset in background
    focal_gamma: float = 2.0        # Focal Loss gamma; 0 = plain CrossEntropy
    mag_sat: float = 5.0
    cap_threshold: float = 12.0
    offset_scale: float = 20.0       # Stage6 output_scale (was 5, saturated)
    seg_base_ch: int = 32           # SegHead base channels
    learnable_stage1: bool = True   # Use learnable CNN stem in Stage1

    # ── Multi-class ──
    num_classes: int = 7             # total classes: 1 background + 6 defect types
    offset_fusion_alpha: float = 0.1 # offset→edge weight in seg_logits fusion
    multi_scale_eval: bool = True    # TTA at 320/480/640

    # ── Cross-defect generalisation ──
    holdout_class: int = -1          # class ID to hold out (1..6); -1 = train on all

    # ── Augmentation ──
    augment: bool = True

    # ── Class names ──
    class_names: tuple = (
        "background",
        "missing_hole", "mouse_bite", "open_circuit",
        "short", "spur", "spurious_copper",
    )


# Singleton
cfg = Config()
