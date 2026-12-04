# Weekly Challenge 45: Transformer Core (Scaled Dot-Product Self-Attention from Scratch)

## Description
For Week 45, I implemented the mathematical engine behind modern Transformer architectures: **Scaled Dot-Product Self-Attention**, built entirely from scratch using pure NumPy.

While Recurrent Neural Networks (Week 43) process longitudinal student trajectories sequentially—suffering from vanishing gradients over long timelines—Self-Attention evaluates every semester in parallel. It computes dynamic pairwise relevance scores across the entire sequence, allowing the model to identify which past academic events carry the highest weight in explaining a student's current dropout risk.

## How it works (The Math)
Given an input sequence matrix $X \in \mathbb{R}^{T \times d_{\text{model}}}$, the layer projects the data into three subspaces using learnable weight matrices ($W_Q, W_K, W_V$):
$$Q = X W_Q, \quad K = X W_K, \quad V = X W_V$$

The attention output is then computed via the canonical Transformer equation:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

* **Scaling ($\frac{1}{\sqrt{d_k}}$):** Prevents dot products from growing too large in high dimensions, which would push the Softmax function into regions with extremely small gradients.
* **Attention Matrix:** The Softmax output produces a $T \times T$ probability matrix where each row sums to $1.0$, quantifying the exact contextual influence of every time step on every other time step.

## Technical Highlights
* **Pure Matrix Operations:** Zero Deep Learning frameworks used; all projections, dot products, and scaling are vectorized in NumPy.
* **Numerical Stability:** Implemented shift-invariant Softmax (`x - max(x)`) to prevent exponential overflow.

## Dependencies
* Python 3.14.3
* NumPy
