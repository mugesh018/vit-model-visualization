# Vision Transformer (ViT) Class-Relevant Visualization

## 1. Setup & Quickstart

```bash
conda create -n vit_viz python=3.11 -y
conda activate vit_viz
pip install -r requirements.txt

# Run visualization on the included sample image or any custom RGB image
python main.py --image sample_input.jpg --output vit_visualization_output.png
```

## 2. Approach & ViT Architectural Adaptation

Unlike Convolutional Neural Networks (CNNs), a Vision Transformer (`ViT-B/16`) splits a $224\times 224$ image into $14\times 14 = 196$ non-overlapping $16\times 16$ patches, prepends a learnable `[CLS]` token ($N = 197$ tokens), and propagates representations through 12 Multi-Head Self-Attention (MHSA) encoder blocks with residual skip connections.

To visualize which image regions drive a specific class prediction without using any external interpretability library:

1. **Explicit Differentiable Q-K-V Attention Capture (`vit_visualizer.py`):** PyTorch's fused `scaled_dot_product_attention` kernel detaches internal attention weights from autograd. Each encoder block's `nn.MultiheadAttention` forward pass is replaced with an explicit pure-PyTorch linear projection (`in_proj_weight`) and scaled dot-product attention $\text{softmax}(QK^T / \sqrt{d_h})$ with `.retain_grad()`, preserving exact pretrained weights while exposing per-head attention matrices $A^{(l)} \in \mathbb{R}^{H \times N \times N}$ and gradients $\nabla A^{(l)} = \frac{\partial y_c}{\partial A^{(l)}}$.
2. **Class-Specific Gradient Weighting:** Raw self-attention is class-agnostic and mixes background context across heads. Following Chefer et al. (CVPR 2021), each attention head is weighted by positive gradient-attention alignment:
   $$\bar{A}^{(l)} = \mathbb{E}_{h}\left[\max\left(0, \nabla A^{(l)} \odot A^{(l)}\right)\right]$$
3. **Residual-Aware Attention Rollout:** Because every ViT block adds a residual connection ($\mathbf{z}_{l} = \mathbf{z}_{l-1} + \text{MHSA}(\text{LN}(\mathbf{z}_{l-1}))$), attention weights from layer $l$ alone do not trace back to input patches. Initializing $R^{(0)} = I_{197}$, relevance is propagated across all 12 layers:
   $$R^{(l)} = \text{RowNorm}\left(\bar{A}^{(l)} + I_{197}\right) R^{(l-1)}$$
4. **Spatial Projection:** The `[CLS]` row vector $R^{(L)}_{0, 1:197}$ represents each input patch's cumulative causal contribution to the classification token. Reshaping this 196-element vector to $14\times 14$ and bilinearly upsampling to $224\times 224$ produces the final heatmap overlay.

## 3. Key Implementation Decisions & Assumptions

* **Model Choice:** Pretrained `torchvision.models.vit_b_16` (`IMAGENET1K_V1`) for clean, standard PyTorch modularity without third-party model wrappers.
* **Target Logit vs. Post-Softmax Backprop:** Backpropagating the pre-softmax logit $y_c$ avoids softmax saturation effects when baseline prediction confidence is high.
* **ReLU Gradient Filtering:** Clamping $\nabla A^{(l)} \odot A^{(l)}$ at zero suppresses negative cross-class interference so only features positively supporting class $c$ are accumulated.
* **Assumption:** Bilinear interpolation from the $14\times 14$ patch grid provides smooth localization, though spatial granularity is inherently bounded by the $16\times 16\text{ px}$ patch tokenization resolution.

## 4. Validation of Correctness (Perturbation Faithfulness Test)

To verify quantitatively that the highlighted regions are causally responsible for the model's prediction rather than visual artifacts, `main.py` performs a paired **Deletion Patch Perturbation Test**:

* **Top-20% Relevant Regions Masked:** Replacing the top $20\%$ highest-scoring pixels with the ImageNet channel mean (`0.0` in normalized tensor space) collapses target-class confidence.
* **Bottom-20% Irrelevant Regions Masked:** Masking an equal area ($20\%$) of the lowest-scoring background pixels retains substantially higher confidence.
* **Measured Results on `sample_input.jpg` (`Original Ginger Tabby Cat Photo`):**
  * Predicted Class: `[282] tiger cat`
  * Baseline Confidence: `23.09%`
  * Confidence after masking Top-20% relevant pixels: `2.59%` (`-20.50%` drop / `88.8%` relative drop)
  * Confidence after masking Bottom-20% background pixels: `10.92%` (`-12.17%` drop)