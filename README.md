# SPPNet PyTorch CIFAR-10 Demo

This workspace deploys a small PyTorch SPPNet experiment around
`yifanjiang19/sppnet-pytorch`. The upstream repository only provides an SPP
layer, so this project adds a trainable CIFAR-10 classifier and feature export
scripts.

## Environment

The current machine already has:

- Python 3.12
- PyTorch / torchvision with CUDA 12.8
- NVIDIA GPU support

If another machine needs setup, install PyTorch from the official selector:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install numpy matplotlib pillow
```

## Train

```powershell
python src/train.py
```

Default training uses CIFAR-10 resized to `128x128`, batch size `64`, `3`
epochs, Adam, and CUDA when available. The checkpoint is saved to:

```text
outputs/checkpoints/sppnet_cifar10_demo.pt
```

## Export Feature Images

```powershell
python src/export_features.py
```

Outputs are written to `outputs/features/`:

- `input.png`
- `conv1_features.png`
- `last_conv_features.png`
- `spp_1x1.png`
- `spp_2x2.png`
- `spp_4x4.png`
- `spp_21x256.png`
- matching `.npy` arrays and `shapes.json`

The SPP levels are `[1, 2, 4]`, so the concatenated pooled feature image has
`1 + 4 + 16 = 21` rows and `256` columns.
