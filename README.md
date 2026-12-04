# MHWNet: In-Forward Mask-Guided Refinement for Abdominal Muscle and Fat Segmentation in Computed Tomography

Official reference implementation of **MHWNet** (Mask-guided Hierarchical W-shaped Network) for joint segmentation of skeletal muscle, subcutaneous adipose tissue (SAT), visceral adipose tissue (VAT), and intermuscular adipose tissue (IMAT) on abdominal CT.

MHWNet combines a shared dual-path W-shaped encoder–decoder backbone with lightweight structure-specific prediction heads and **differentiable in-forward mask-guided refinement**: continuous coarse softmax class probabilities gate foreground feature maps while reusing head parameters ($M_k$ and $W_k$) between coarse and refined passes.

## Repository Contents

```
MHWNet/
├── mhwnet_core.py                                           # Standalone PyTorch architecture (no nnunetv2 dependency)
├── trainer/
│   └── nnUNetTrainer_WNet2D_MultiStructureHeads_MaskAttention.py  # Complete nnU-Net v2 trainer used in the paper
├── configs/
│   └── splits_final.json                                    # Patient-level five-fold cross-validation split (995 cases)
├── requirements.txt                                         # Python dependencies
└── LICENSE                                                  # Apache License 2.0
```

## Standalone Core Usage (No `nnunetv2` Required)

`mhwnet_core.py` provides the self-contained PyTorch implementation of `MDCFBlock`, `MaskAttention`, `StructureSpecificHead`, and `WNet2D_MultiStructureHeads` (`MHWNet`), supporting `mask_mode` options `"probs"`, `"identity"`, `"zeros"`, and `"detached"` (corresponding to variants `A0`, `A1`, `M1`, and `M2` in the paper):

```python
import torch
from mhwnet_core import MHWNet

model = MHWNet(in_channel=1, num_classes=5, deep_supervised=True, use_mask_attention=True)
x = torch.randn(2, 1, 512, 512)
outputs = model(x)  # [R, C, Y_1/2, Y_1/4, Y_1/8]
```

## Full nnU-Net v2 Training and Inference

### 1. Installation

```bash
conda create -n mwnet python=3.10
conda activate mwnet
pip install -r requirements.txt
```

Set the nnU-Net environment variables:

```bash
export nnUNet_raw=/path/to/nnUNet_raw
export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
export nnUNet_results=/path/to/nnUNet_results
```

### 2. Data Preparation

1. Convert your dataset to nnU-Net v2 format:

   | Label | Structure |
   |---|---|
   | 0 | Background |
   | 1 | Skeletal muscle |
   | 2 | Subcutaneous adipose tissue (SAT) |
   | 3 | Visceral adipose tissue (VAT) |
   | 4 | Intermuscular adipose tissue (IMAT) |

2. Plan and preprocess:

   ```bash
   nnUNetv2_plan_and_preprocess -d DATASET_ID --verify_dataset_integrity
   ```

3. (Optional) Copy the five-fold patient-level split definition (`configs/splits_final.json`) to `$nnUNet_preprocessed/Dataset{ID}_YourName/`.

### 3. Training & Inference

The trainer in `trainer/nnUNetTrainer_WNet2D_MultiStructureHeads_MaskAttention.py` implements the paper protocol ($512\times 512$ patches, 500 epochs, SGD with Nesterov momentum 0.99, initial learning rate $10^{-3}$, final-epoch checkpoint):

```bash
export PYTHONPATH=/path/to/MHWNet/trainer:$PYTHONPATH
nnUNetv2_train DATASET_ID 2d 0 -tr nnUNetTrainer_WNet2D_MultiStructureHeads_MaskAttention -p nnUNetPlans --c
```

Repeat with folds `1`–`4` for five-fold cross-validation, and run inference with:

```bash
nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d DATASET_ID \
  -tr nnUNetTrainer_WNet2D_MultiStructureHeads_MaskAttention \
  -p nnUNetPlans -c 2d -f 0 1 2 3 4 -chk checkpoint_final.pth
```

## Notes

- Dataset-A patient CT volumes and annotations are not publicly distributed due to patient privacy, ethical, and institutional data-governance restrictions.
- External evaluation used the public SAROS (Version 2) dataset from The Cancer Imaging Archive (`https://doi.org/10.25737/SZ96-ZG60`), with IMAT predictions mapped to background during three-class SAROS evaluation.
- Released under the **Apache License 2.0** (`LICENSE`).

## Citation

```bibtex
@article{fang2026mhwnet,
  title   = {MHWNet: In-Forward Mask-Guided Refinement for Abdominal Muscle and Fat Segmentation in Computed Tomography},
  author  = {Fang, Rongxiang and Ke, Yifan and Hu, Junjiang and Li, Jingshuo and Liang, Xiaoqian and Li, Zhenhui},
  journal = {Bioengineering},
  year    = {2026}
}
```
