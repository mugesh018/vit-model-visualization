import argparse
import os
import urllib.request
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from vit_visualizer import ViTGradientAttentionRollout


# ImageNet mean & std for de-normalizing tensors back to RGB display images
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SAMPLE_IMAGE_URL = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"


def tensor_to_rgb(tensor: torch.Tensor) -> np.ndarray:
    img = tensor.permute(1, 2, 0).numpy()
    img = (img * IMAGENET_STD) + IMAGENET_MEAN
    return np.clip(img, 0.0, 1.0)


def create_overlay(rgb_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.50) -> np.ndarray:
    heatmap_uint8 = np.uint8(255 * heatmap)
    colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = (1.0 - alpha) * rgb_img + alpha * colored_rgb
    return np.clip(overlay, 0.0, 1.0)


def ensure_image(image_path: str) -> str:
    if os.path.exists(image_path):
        return image_path
    print(f"[Setup] '{image_path}' not found locally. Downloading sample image from PyTorch Hub...")
    urllib.request.urlretrieve(SAMPLE_IMAGE_URL, image_path)
    return image_path


def run_visualization(
    image_path: str,
    output_path: str = "vit_visualization_output.png",
    overlay_only_path: str = "vit_overlay_only.png",
    target_class: int = None,
) -> None:
    image_path = ensure_image(image_path)
    pil_img = Image.open(image_path).convert("RGB")

    explainer = ViTGradientAttentionRollout()
    input_tensor = explainer.preprocess(pil_img)

    heatmap, cls_idx, cls_name, conf = explainer.explain(input_tensor, target_class=target_class)
    metrics = explainer.validate_faithfulness(input_tensor, heatmap, cls_idx, mask_ratio=0.20)

    rgb_224 = tensor_to_rgb(input_tensor)
    overlay = create_overlay(rgb_224, heatmap, alpha=0.48)
    masked_rgb = tensor_to_rgb(metrics["x_top_masked"])

    # Save clean standalone overlay image
    plt.imsave(overlay_only_path, overlay)

    # Save comprehensive 4-panel validation figure
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), dpi=150)

    axes[0].imshow(rgb_224)
    axes[0].set_title(f"Input (224x224)\nPred: {cls_name} ({conf*100:.1f}%)", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    im = axes[1].imshow(heatmap, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title("ViT Gradient-Attention\nRollout Map (14x14 -> 224)", fontsize=10, fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(overlay)
    axes[2].set_title(f"Class-Relevant Overlay\n(Class ID: {cls_idx})", fontsize=10, fontweight="bold")
    axes[2].axis("off")

    axes[3].imshow(masked_rgb)
    axes[3].set_title(
        f"Top-20% Relevant Masked\nConf: {metrics['top_20pct_masked_confidence']*100:.1f}% "
        f"(Drop: -{metrics['top_20pct_drop']*100:.1f}%)",
        fontsize=10,
        fontweight="bold",
    )
    axes[3].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    print("\n--- ViT Visualization & Faithfulness Summary ---")
    print(f"Model Architecture        : Pretrained ViT-B/16 (ImageNet-1K)")
    print(f"Input Image               : {image_path}")
    print(f"Target Class              : [{cls_idx}] {cls_name}")
    print(f"Baseline Confidence       : {metrics['baseline_confidence']*100:.2f}%")
    print(f"Top-20% Masked Confidence : {metrics['top_20pct_masked_confidence']*100:.2f}% "
          f"(Drop: {metrics['top_20pct_drop']*100:.2f}%)")
    print(f"Bot-20% Masked Confidence : {metrics['bottom_20pct_masked_confidence']*100:.2f}% "
          f"(Drop: {metrics['bottom_20pct_drop']*100:.2f}%)")
    print(f"Saved Overlay Image       : {overlay_only_path}")
    print(f"Saved 4-Panel Report Fig  : {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vision Transformer Class-Relevant Visualization")
    parser.add_argument("--image", default="sample_input.jpg", help="Path to input RGB image")
    parser.add_argument("--output", default="vit_visualization_output.png", help="4-panel output path")
    parser.add_argument("--overlay", default="vit_overlay_only.png", help="Standalone overlay output path")
    parser.add_argument("--target-class", type=int, default=None, help="Optional ImageNet class index")
    args = parser.parse_args()

    run_visualization(
        image_path=args.image,
        output_path=args.output,
        overlay_only_path=args.overlay,
        target_class=args.target_class,
    )
