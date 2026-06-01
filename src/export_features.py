from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image

from model import SmallSPPNet


CIFAR10_MEAN = torch.tensor((0.4914, 0.4822, 0.4465)).view(3, 1, 1)
CIFAR10_STD = torch.tensor((0.2470, 0.2435, 0.2616)).view(3, 1, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export SPPNet feature visualizations.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/checkpoints/sppnet_cifar10_demo.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/features"))
    parser.add_argument("--sample-index", type=int, default=0)
    return parser.parse_args()


def normalize_channels(feature_map: torch.Tensor, max_channels: int = 64) -> torch.Tensor:
    channels = feature_map[:max_channels].detach().cpu()
    flat = channels.flatten(start_dim=1)
    mins = flat.min(dim=1).values.view(-1, 1, 1)
    maxs = flat.max(dim=1).values.view(-1, 1, 1)
    return ((channels - mins) / (maxs - mins + 1e-8)).unsqueeze(1)


def save_heatmap(array: np.ndarray, path: Path, title: str) -> None:
    height = max(2.2, min(8.0, array.shape[0] * 0.35))
    plt.figure(figsize=(12, height))
    plt.imshow(array, aspect="auto", cmap="viridis")
    plt.colorbar(fraction=0.025, pad=0.02)
    plt.title(title)
    plt.xlabel("Channel")
    plt.ylabel("SPP bin")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = SmallSPPNet(num_classes=checkpoint.get("num_classes", 10)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(tuple(CIFAR10_MEAN.flatten()), tuple(CIFAR10_STD.flatten())),
        ]
    )
    test_set = datasets.CIFAR10(root=str(args.data_dir), train=False, download=True, transform=transform)
    image, label = test_set[args.sample_index]

    with torch.no_grad():
        features = model.extract_features(image.unsqueeze(0).to(device))
        logits = model(image.unsqueeze(0).to(device))
        pred = int(logits.argmax(dim=1).item())

    input_image = torch.clamp(image.cpu() * CIFAR10_STD + CIFAR10_MEAN, 0, 1)
    save_image(input_image, args.output_dir / "input.png")

    conv1_grid = make_grid(normalize_channels(features.conv1[0]), nrow=8, padding=2)
    save_image(conv1_grid, args.output_dir / "conv1_features.png")
    np.save(args.output_dir / "conv1_features.npy", features.conv1[0].detach().cpu().numpy())

    last_conv_grid = make_grid(normalize_channels(features.conv_features[0]), nrow=16, padding=2)
    save_image(last_conv_grid, args.output_dir / "last_conv_features.png")
    np.save(args.output_dir / "last_conv_features.npy", features.conv_features[0].detach().cpu().numpy())

    shapes: dict[str, object] = {
        "sample_index": args.sample_index,
        "true_label": int(label),
        "pred_label": pred,
        "classifier_input_dim": model.spp_dim,
        "conv1_features": list(features.conv1[0].shape),
        "last_conv_features": list(features.conv_features[0].shape),
    }

    for level, tensor in features.spp_by_level.items():
        array = tensor[0].detach().cpu().numpy()
        shapes[f"spp_{level}x{level}"] = list(array.shape)
        np.save(args.output_dir / f"spp_{level}x{level}.npy", array)
        save_heatmap(array, args.output_dir / f"spp_{level}x{level}.png", f"SPP {level}x{level}: {array.shape}")

    spp_concat = features.spp_concat[0].detach().cpu().numpy()
    shapes["spp_21x256"] = list(spp_concat.shape)
    np.save(args.output_dir / "spp_21x256.npy", spp_concat)
    save_heatmap(spp_concat, args.output_dir / "spp_21x256.png", f"SPP concat: {spp_concat.shape}")

    with (args.output_dir / "shapes.json").open("w", encoding="utf-8") as handle:
        json.dump(shapes, handle, indent=2)

    print(json.dumps(shapes, indent=2))


if __name__ == "__main__":
    main()
