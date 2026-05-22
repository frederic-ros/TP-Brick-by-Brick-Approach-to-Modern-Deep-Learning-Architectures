#!/usr/bin/env python3
"""
TP1 — Chapter 2: Self-Attention — corrected Spyder version

How to use in Spyder:
  F5           : run the whole script
  Ctrl+Enter   : run the current cell (# %% delimiter)
  Plots appear in the Plots panel or external window depending on Spyder backend.

If plots do not appear:
  In Spyder console, run:
      %matplotlib qt
  then relaunch the script.

Pedagogical goal:
  Build a minimal self-attention layer with numpy.
  Train it on a toy task where the target depends only on the LAST token.
  Pool with last-token pooling (GPT-style) so the model can route information
  through attention.
  Then inspect the learned attention pattern.

Note on the training method:
  Training uses NUMERICAL gradients (finite differences). This is intentionally
  slow but transparent: every parameter update is computed without an autograd
  framework. With only 200 samples and 30 epochs, convergence is partial.
  The goal is to make the mechanism visible, not to reach low loss.
  For a faster autograd version, see the comment at the bottom of the script.
"""

# ================================================================
# CONFIGURATION — all parameters here, safe to change
# ================================================================
SEQ_LEN    = 5       # number of vectors per input sequence
D_MODEL    = 8       # dimension of each input vector
N_SAMPLES  = 1000    # number of training examples
D_K        = 8       # Q, K, V projection dimension
N_EPOCHS   = 30      # numerical gradient is slow; keep low
BATCH_SIZE = 50
LR         = 0.01

# ================================================================
# Imports
# ================================================================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)
plt.style.use("seaborn-v0_8-whitegrid")
plt.ion()  # Helps Spyder display figures interactively


# %% [1] Dataset
def generate_data(n):
    """
    Generate random sequences.

    Target:
      y = sum of the LAST vector only.

    Why this task?
      The model should learn that the last token carries the useful information.
      Attention should therefore put more weight on the last token.
    """
    X = np.random.randn(n, SEQ_LEN, D_MODEL)
    y = X[:, -1, :].sum(axis=1, keepdims=True)
    return X, y


X_train, y_train = generate_data(N_SAMPLES)
X_val, y_val = generate_data(200)

print(f"X_train: {X_train.shape} | y_train: {y_train.shape}")
print("Target = sum of last vector. Model must learn to focus on the last token.")


# %% [2] Softmax and SimpleSelfAttention
def softmax(x):
    """
    Stable softmax.
    """
    x = np.asarray(x)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / (e.sum(axis=-1, keepdims=True) + 1e-12)


class SimpleSelfAttention:
    """
    Minimal scaled dot-product self-attention.

    Input:
      X shape = (T, d_model)

    Output:
      Z shape = (T, d_k)
      A shape = (T, T)
    """
    def __init__(self, d_model, d_k):
        self.d_k = d_k

        # Xavier-like initialization.
        s = np.sqrt(1.0 / d_model)
        self.WQ = np.random.randn(d_model, d_k) * s
        self.WK = np.random.randn(d_model, d_k) * s
        self.WV = np.random.randn(d_model, d_k) * s
        self.last_A = None

    def forward(self, X):
        Q = X @ self.WQ
        K = X @ self.WK
        V = X @ self.WV

        scores = Q @ K.T / np.sqrt(self.d_k)
        A = softmax(scores)
        Z = A @ V

        self.last_A = A
        return Z, A


attn = SimpleSelfAttention(D_MODEL, D_K)
Z_t, A_t = attn.forward(X_train[0])

print(f"\nInput: {X_train[0].shape} | Z: {Z_t.shape} | A: {A_t.shape}")
print("Row sums:", A_t.sum(axis=1).round(4), "<- all must equal 1")


# %% [3] Complete attention model
class SimpleDense:
    """
    One linear layer.
    """
    def __init__(self, d_in, d_out):
        self.W = np.random.randn(d_in, d_out) * np.sqrt(2.0 / d_in)
        self.b = np.zeros(d_out)

    def forward(self, x):
        return x @ self.W + self.b


class AttentionModel:
    """
    Self-attention + last-token pooling + linear regression head.

    Why last-token pooling instead of mean pooling?
      Mean pooling averages Z across all tokens, which dilutes whatever
      structure attention has learned. Last-token pooling reads only the
      attention output of the final token. Through attention, this token
      can route information from any other position. This is the strategy
      used by GPT-family models for the next-token prediction.
      Encoders (BERT, RoBERTa) instead pool from a special [CLS] token
      placed at position 0.
    """
    def __init__(self):
        self.attn = SimpleSelfAttention(D_MODEL, D_K)
        self.dense = SimpleDense(D_K, 1)

    def forward(self, X):
        Z, A = self.attn.forward(X)
        z_last = Z[-1]                       # last-token pooling
        pred = self.dense.forward(z_last)
        return float(pred[0]), A


model = AttentionModel()
pred, A = model.forward(X_train[0])

print(f"\nInitial prediction: {pred:.4f} | Target: {y_train[0, 0]:.4f}")


# %% [4] Training with numerical gradient
def mse_loss(p, t):
    return (p - t) ** 2


def evaluate_mse(model, X_data, y_data, max_items=None):
    """
    Compute mean squared error on a dataset.
    """
    n = len(X_data) if max_items is None else min(max_items, len(X_data))
    losses = [
        mse_loss(model.forward(X_data[i])[0], y_data[i, 0])
        for i in range(n)
    ]
    return float(np.mean(losses))


def train(model, X_data, y_data, n_epochs=N_EPOCHS, lr=LR, batch_size=BATCH_SIZE):
    """
    Educational training using numerical gradients.

    This is intentionally slow but readable.
    It updates WQ, WK, WV and the final dense layer.
    """
    params = [
        model.attn.WQ,
        model.attn.WK,
        model.attn.WV,
        model.dense.W,
        model.dense.b,
    ]

    losses = []
    val_losses = []
    eps = 1e-5
    n = len(X_data)

    for epoch in range(n_epochs):
        perm = np.random.permutation(n)
        epoch_losses = []

        for start in range(0, n, batch_size):
            batch_idx = perm[start:start + batch_size]
            bX = X_data[batch_idx]
            by = y_data[batch_idx, 0]

            for param in params:
                grad = np.zeros_like(param)
                it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])

                while not it.finished:
                    ix = it.multi_index
                    orig = param[ix]

                    param[ix] = orig + eps
                    lp = np.mean([
                        mse_loss(model.forward(bX[i])[0], by[i])
                        for i in range(len(batch_idx))
                    ])

                    param[ix] = orig - eps
                    lm = np.mean([
                        mse_loss(model.forward(bX[i])[0], by[i])
                        for i in range(len(batch_idx))
                    ])

                    grad[ix] = (lp - lm) / (2 * eps)
                    param[ix] = orig

                    it.iternext()

                param -= lr * grad

            batch_loss = np.mean([
                mse_loss(model.forward(bX[i])[0], by[i])
                for i in range(len(batch_idx))
            ])
            epoch_losses.append(batch_loss)

        train_loss = float(np.mean(epoch_losses))
        val_loss = evaluate_mse(model, X_val, y_val, max_items=100)

        losses.append(train_loss)
        val_losses.append(val_loss)

        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch + 1}/{n_epochs} "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"
            )

    return losses, val_losses


print(f"\nTraining: {N_EPOCHS} epochs, lr={LR}, batch={BATCH_SIZE}")
print("Note: numerical gradients are slow; training uses only first 200 samples.")

model_demo = AttentionModel()
losses, val_losses = train(model_demo, X_train[:200], y_train[:200])

plt.figure(figsize=(8, 4))
plt.plot(range(1, len(losses) + 1), losses, "b-o", markersize=4, label="train")
plt.plot(range(1, len(val_losses) + 1), val_losses, "r-s", markersize=4, label="validation")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training convergence")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# %% [5] Attention analysis
_, A_w = model_demo.forward(X_train[0])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(
    A_w,
    ax=axes[0],
    cmap="Blues",
    vmin=0,
    vmax=1,
    xticklabels=[f"T{i}" for i in range(SEQ_LEN)],
    yticklabels=[f"T{i}" for i in range(SEQ_LEN)],
    annot=True,
    fmt=".2f",
)

axes[0].set_title(
    "Attention matrix A\n"
    "Rows = queries | Cols = keys\n"
    "A[i,j] = token i attends to token j"
)

# Since we use last-token pooling, what really matters is
# the LAST ROW of the attention matrix:
# it shows where the prediction-carrying token looks.
last_row = A_w[-1]

bar_colors = ["steelblue"] * (SEQ_LEN - 1) + ["tomato"]
axes[1].bar(range(SEQ_LEN), last_row, color=bar_colors)
axes[1].set_xticks(range(SEQ_LEN))
axes[1].set_xticklabels([f"T{i}" for i in range(SEQ_LEN)])
axes[1].set_ylim(0, max(1.0, last_row.max() + 0.05))
axes[1].set_title(
    "Attention from the LAST token (the one we read)\n"
    "Red bar = last token attending to itself"
)
axes[1].set_ylabel("Attention weight")

plt.tight_layout()
plt.show()

print(f"\nAttention from last token to itself: {last_row[-1]:.3f}")
print(f"Attention from last token across positions: {last_row.round(3)}")
print(
    "Note: with numerical-gradient training on 200 samples, the attention\n"
    "is not always sharply peaked. What matters pedagogically is that the\n"
    "model uses last-token pooling and that V projects useful information\n"
    "from the LAST input vector into the output. The attention pattern is\n"
    "one of several internal solutions the model can find."
)


# %% [5b] Visualisation of learned projection matrices W_Q, W_K, W_V
# ----------------------------------------------------------------------
# The TP énoncé section 5 asks to "Extract the matrices W_Q, W_K, W_V
# and visualise them". This block adds heatmaps of the three projection
# matrices after training, which lets students see what the model
# learned beyond just the attention pattern.
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

WQ = model_demo.attn.WQ
WK = model_demo.attn.WK
WV = model_demo.attn.WV

for ax, M, name in zip(axes, [WQ, WK, WV], ["W_Q", "W_K", "W_V"]):
    sns.heatmap(
        M,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        annot=True,
        fmt=".2f",
        xticklabels=[f"k{i}" for i in range(D_K)],
        yticklabels=[f"d{i}" for i in range(D_MODEL)],
        cbar_kws={"shrink": 0.7},
    )
    ax.set_title(f"{name}  (shape: {M.shape})")
    ax.set_xlabel("output dim")
    ax.set_ylabel("input dim")

plt.suptitle(
    "Projection matrices learned by the self-attention layer\n"
    "Each column = one of d_k learned projections of the input"
)
plt.tight_layout()
plt.show()

print(
    "\nLearned projection summaries:"
    f"\n  ||W_Q|| Frobenius: {np.linalg.norm(WQ):.3f}"
    f"\n  ||W_K|| Frobenius: {np.linalg.norm(WK):.3f}"
    f"\n  ||W_V|| Frobenius: {np.linalg.norm(WV):.3f}"
    "\n  These should differ from their initial values; the columns of W_V"
    "\n  in particular encode WHICH features of the input get propagated."
)


# %% [6] Scaling effect
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

np.random.seed(0)
Xd = np.random.randn(5, D_MODEL)

for i, (label, scale) in enumerate([
    ("No scaling (x1)", 1.0),
    ("Correct (/sqrt(d_k))", 1.0 / np.sqrt(D_K)),
    ("Over-scaling (/d_k)", 1.0 / D_K),
]):
    WQ = np.random.randn(D_MODEL, D_K)
    WK = np.random.randn(D_MODEL, D_K)
    A = softmax((Xd @ WQ) @ (Xd @ WK).T * scale)
    H = (-A * np.log(A + 1e-9)).sum(axis=1).mean()

    sns.heatmap(
        A,
        ax=axes[i],
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".2f",
    )
    axes[i].set_title(f"{label}\nEntropy: {H:.2f}")

plt.suptitle("Scaling controls softmax sharpness and gradient stability")
plt.tight_layout()
plt.show()


# %% [7] Quick prediction examples
print("\nPrediction examples after training:")

for i in range(5):
    pred, _ = model_demo.forward(X_val[i])
    true = y_val[i, 0]
    print(f"  sample {i}: pred={pred:+.3f} | true={true:+.3f} | error={pred - true:+.3f}")


# %% [synthesis] Final summary
print(
    "\nWHAT YOU BUILT AND TESTED:\n"
    "  1. A minimal scaled dot-product self-attention layer.\n"
    "  2. A toy model that predicts the sum of the last token.\n"
    "  3. Numerical-gradient training, slow but transparent.\n"
    "  4. Attention visualization: which tokens receive attention?\n"
    "  5. Scaling experiment: why divide scores by sqrt(d_k)?\n"
    "\n"
    "Main takeaway:\n"
    "  Self-attention learns relationships between tokens by comparing queries and keys.\n"
    "  Scaling by sqrt(d_k) prevents the softmax from becoming too saturated.\n"
)

print("Expected figures:")
print("  1. training and validation loss")
print("  2. attention matrix + mean attention bar chart")
print("  3. scaling effect heatmaps")

print("\nSpyder note:")
print("  If plots do not appear, run '%matplotlib qt' in the Spyder console and relaunch.")


# %% [bonus] Faster training with PyTorch autograd (optional)
#
# The numerical-gradient version above is intentionally slow but fully transparent.
# If you want to confirm that the architecture is sound and converges well with a
# proper optimizer, uncomment the block below. It uses PyTorch and reaches a much
# lower loss (typically below 1.0 in seconds).
#
# import torch
# import numpy as np
#
# torch.manual_seed(42)
#
# class TorchAttention(torch.nn.Module):
#     def __init__(self):
#         super().__init__()
#         s = (1.0 / D_MODEL) ** 0.5
#         self.WQ = torch.nn.Parameter(torch.randn(D_MODEL, D_K) * s)
#         self.WK = torch.nn.Parameter(torch.randn(D_MODEL, D_K) * s)
#         self.WV = torch.nn.Parameter(torch.randn(D_MODEL, D_K) * s)
#         self.head = torch.nn.Linear(D_K, 1)
#     def forward(self, X):
#         Q = X @ self.WQ
#         K = X @ self.WK
#         V = X @ self.WV
#         A = torch.softmax(Q @ K.transpose(-1, -2) / (D_K ** 0.5), dim=-1)
#         Z = A @ V
#         return self.head(Z[:, -1]), A
#
# X_t = torch.tensor(X_train, dtype=torch.float32)
# y_t = torch.tensor(y_train, dtype=torch.float32)
# m = TorchAttention()
# opt = torch.optim.Adam(m.parameters(), lr=0.01)
# for epoch in range(80):
#     opt.zero_grad()
#     pred, _ = m(X_t)
#     loss = ((pred - y_t) ** 2).mean()
#     loss.backward()
#     opt.step()
# print(f"PyTorch version final loss: {loss.item():.4f}")
