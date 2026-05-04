#!/usr/bin/env python3
"""Export CLIP PyTorch weights to SafeTensors format for ClipSharp."""

import sys
import torch
import clip
from safetensors.torch import save_file


def export_clip_weights(model_name: str, output_path: str):
    """Export a CLIP model's weights to SafeTensors format.

    Args:
        model_name: CLIP model name (e.g., 'ViT-B/32', 'RN50')
        output_path: Path for the output .safetensors file
    """
    print(f"Loading CLIP model: {model_name}")
    model, preprocess = clip.load(model_name, device="cpu")

    state_dict = model.state_dict()

    # Convert all tensors to float32 for maximum compatibility
    float_state_dict = {}
    for key, tensor in state_dict.items():
        float_state_dict[key] = tensor.float()
        print(f"  {key}: {list(tensor.shape)} ({tensor.dtype})")

    print(f"\nSaving to: {output_path}")
    save_file(float_state_dict, output_path)
    print(f"Done! Saved {len(float_state_dict)} tensors.")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python ExportWeights.py <model_name> <output_path>")
        print("Example: python ExportWeights.py ViT-B/32 clip_vit_b32.safetensors")
        print(f"\nAvailable models: {clip.available_models()}")
        sys.exit(1)

    export_clip_weights(sys.argv[1], sys.argv[2])
