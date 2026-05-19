# P²-Net: Paper-to-Paper Alignment for Joint Anomaly Detection and Segmentation

Official PyTorch implementation of P²-Net, a unified seven-stage framework that reformulates industrial surface inspection as paper-to-paper alignment.

## Overview

P²-Net decomposes an input image into three learned "paper" channels, predicts a dense offset field via a transformer pipeline, and identifies anomalies as misalignment residuals. A compact segmentation head simultaneously produces multi-class defect predictions.

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision
- numpy, scikit-learn, matplotlib

## Quick Start

### Training

```bash
# Full model on MixedPCB
python train_supervised.py --ablation full

# Ablation variants
python train_supervised.py --ablation no_stage4
python train_supervised.py --ablation no_cross
```

### Evaluation

```bash
# Segmentation metrics
python eval_ablation.py

# Anomaly detection metrics
python eval_anomaly.py --checkpoint weights/p2net_full_best.pt
```

## Dataset

The MixedPCB dataset is available at the original authors' repository. Please refer to the paper for details.

## Citation

```bibtex
@article{zhang2025p2net,
  title={P²-Net: Paper-to-Paper Alignment for Joint Anomaly Detection and Segmentation},
  author={Zhang, Yong},
  journal={IEEE Transactions on Image Processing},
  year={2025}
}
```

## License

This project is released under the MIT License.
