import math
from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vit_b_16, ViT_B_16_Weights


class ViTGradientAttentionRollout:
    """
    Class-Specific Gradient-Weighted Attention Rollout for Vision Transformers (ViT-B/16).
    Implemented from scratch in pure PyTorch without external interpretability libraries.
    """

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.weights = ViT_B_16_Weights.IMAGENET1K_V1
        self.categories: List[str] = self.weights.meta["categories"]
        self.preprocess = self.weights.transforms()

        self.model = vit_b_16(weights=self.weights).to(self.device)
        self.model.eval()

        self.attn_maps: List[torch.Tensor] = []
        self._patch_encoder_blocks()

    def _patch_encoder_blocks(self) -> None:
        """
        Replaces MultiheadAttention forward in each ViT EncoderBlock with an explicit
        pure-PyTorch Q-K-V self-attention pass so per-head attention maps A^(l) are
        always part of the autograd graph (avoiding PyTorch SDPA fused-kernel detachment).
        """
        for block in self.model.encoder.layers:
            mha: nn.MultiheadAttention = block.self_attention

            def make_explicit_mha(attn_mod: nn.MultiheadAttention):
                def explicit_forward(query, key, value, **kwargs):
                    # ViT EncoderBlock passes batch_first=True tensors: [B, N, D]
                    B, N, D = query.shape
                    H = attn_mod.num_heads
                    head_dim = D // H

                    qkv = F.linear(query, attn_mod.in_proj_weight, attn_mod.in_proj_bias)
                    qkv = qkv.reshape(B, N, 3, H, head_dim).permute(2, 0, 3, 1, 4)
                    q, k, v = qkv[0], qkv[1], qkv[2]  # Each: [B, H, N, head_dim]

                    attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
                    attn_probs = F.softmax(attn_scores, dim=-1)  # [B, H, N, N]
                    if attn_probs.requires_grad:
                        attn_probs.retain_grad()
                    self.attn_maps.append(attn_probs)

                    context = torch.matmul(attn_probs, v)  # [B, H, N, head_dim]
                    context = context.transpose(1, 2).reshape(B, N, D)
                    out = F.linear(context, attn_mod.out_proj.weight, attn_mod.out_proj.bias)
                    return out, attn_probs

                return explicit_forward

            mha.forward = make_explicit_mha(mha)

    def explain(
        self, input_tensor: torch.Tensor, target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, int, str, float]:
        self.attn_maps.clear()
        self.model.zero_grad()

        x = input_tensor.to(self.device)
        if x.ndim == 3:
            x = x.unsqueeze(0)

        logits = self.model(x)
        probs = F.softmax(logits, dim=-1)

        if target_class is None:
            target_class = int(torch.argmax(logits, dim=-1).item())

        confidence = float(probs[0, target_class].item())
        class_name = self.categories[target_class]

        score = logits[0, target_class]
        score.backward()

        num_tokens = self.attn_maps[0].shape[-1]  # 197 = 1 [CLS] + 196 patches
        rollout = torch.eye(num_tokens, device=self.device, dtype=torch.float32)

        for attn in self.attn_maps:
            grad = attn.grad
            if grad is None:
                continue

            # Positive gradient-weighted attention across heads
            cam = torch.clamp(grad * attn, min=0.0).mean(dim=1).squeeze(0)  # [N, N]
            cam = cam + torch.eye(num_tokens, device=self.device, dtype=torch.float32)
            cam = cam / (cam.sum(dim=-1, keepdim=True) + 1e-8)
            rollout = cam @ rollout

        cls_relevance = rollout[0, 1:]  # [196]
        grid_size = int(np.sqrt(cls_relevance.shape[0]))  # 14
        patch_map = cls_relevance.reshape(1, 1, grid_size, grid_size)

        upsampled = F.interpolate(
            patch_map, size=(224, 224), mode="bilinear", align_corners=False
        ).squeeze()

        heatmap = upsampled.detach().cpu().numpy()
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        return heatmap, target_class, class_name, confidence

    @torch.no_grad()
    def validate_faithfulness(
        self, input_tensor: torch.Tensor, heatmap: np.ndarray, target_class: int, mask_ratio: float = 0.20
    ) -> dict:
        x = input_tensor.to(self.device)
        if x.ndim == 3:
            x = x.unsqueeze(0)

        base_prob = float(F.softmax(self.model(x), dim=-1)[0, target_class].item())

        flat = heatmap.flatten()
        high_thresh = np.quantile(flat, 1.0 - mask_ratio)
        low_thresh = np.quantile(flat, mask_ratio)

        high_mask = torch.from_numpy((heatmap >= high_thresh).astype(np.float32)).to(self.device)
        low_mask = torch.from_numpy((heatmap <= low_thresh).astype(np.float32)).to(self.device)

        x_top_masked = x * (1.0 - high_mask.unsqueeze(0).unsqueeze(0))
        x_bot_masked = x * (1.0 - low_mask.unsqueeze(0).unsqueeze(0))

        prob_top_masked = float(F.softmax(self.model(x_top_masked), dim=-1)[0, target_class].item())
        prob_bot_masked = float(F.softmax(self.model(x_bot_masked), dim=-1)[0, target_class].item())

        return {
            "baseline_confidence": base_prob,
            "top_20pct_masked_confidence": prob_top_masked,
            "top_20pct_drop": base_prob - prob_top_masked,
            "bottom_20pct_masked_confidence": prob_bot_masked,
            "bottom_20pct_drop": base_prob - prob_bot_masked,
            "x_top_masked": x_top_masked.squeeze(0).cpu(),
        }