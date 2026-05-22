#!/usr/bin/env python3
"""
TP1 — Chapter 3: Positional Encoding, FFN, LayerNorm — corrected Spyder version

How to use in Spyder:
  F5           : run the whole script
  Ctrl+Enter   : run the current cell (# %% delimiter)
  Plots appear in the Plots panel or external window depending on Spyder backend.

If plots do not appear:
  In Spyder console, run:
      %matplotlib qt
  then relaunch the script.

Pedagogical goal:
  Understand the three components that make Transformer blocks usable:
    1. Positional Encoding: gives order information to attention
    2. FFN: adds non-linear token-wise computation
    3. Residual + LayerNorm: stabilizes deep stacking
"""

# ================================================================
# CONFIGURATION — all parameters here, safe to change
# ================================================================
D_MODEL = 16
D_K     = 8
D_FF    = 4 * D_MODEL
MAX_LEN = 10
NUM_HEADS = 2

# ================================================================
# Imports
# ================================================================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)
plt.style.use("seaborn-v0_8-whitegrid")
plt.ion()  # Helps Spyder display figures interactively


# %% [shared] Utility functions and classes
# ----------------------------------------------------------------
# These classes are shared across the Transformer TPs.
# ----------------------------------------------------------------

def softmax(x):
    """
    Stable softmax.
    Subtracting the max prevents exp overflow.
    """
    x = np.asarray(x)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / (e.sum(axis=-1, keepdims=True) + 1e-12)


def positional_encoding(max_len, d_model):
    """
    Sinusoidal positional encoding.

    Why sinusoidal?
      - deterministic
      - bounded between -1 and 1
      - different frequencies encode different position scales
      - gives the model access to order information
    """
    PE = np.zeros((max_len, d_model))
    pos = np.arange(max_len).reshape(-1, 1)
    i = np.arange(d_model // 2).reshape(1, -1)
    ang = pos / (10000 ** (2 * i / d_model))
    PE[:, 0::2] = np.sin(ang)
    PE[:, 1::2] = np.cos(ang)
    return PE


class AttentionHead:
    """
    One attention head with its own WQ, WK, WV.
    """
    def __init__(self, d_model, d_k):
        s = np.sqrt(1.0 / d_model)
        self.WQ = np.random.randn(d_model, d_k) * s
        self.WK = np.random.randn(d_model, d_k) * s
        self.WV = np.random.randn(d_model, d_k) * s

    def forward(self, x_q, x_kv=None, mask=None):
        xkv = x_kv if x_kv is not None else x_q

        Q = x_q @ self.WQ
        K = xkv @ self.WK
        V = xkv @ self.WV

        scores = Q @ K.T / np.sqrt(self.WQ.shape[1])

        if mask is not None:
            scores = scores + mask

        A = softmax(scores)
        return A @ V, A


class MultiHeadAttention:
    """
    Multi-head attention.

    Corrected version:
      each head is computed once, and both output + attention matrix are kept.
    """
    def __init__(self, d_model, num_heads):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_k = d_model // num_heads
        self.heads = [AttentionHead(d_model, self.d_k) for _ in range(num_heads)]
        self.WO = np.random.randn(d_model, d_model) * np.sqrt(1.0 / d_model)

    def forward(self, x, x_kv=None, mask=None):
        outputs = []
        attentions = []

        for h in self.heads:
            out, A = h.forward(x, x_kv=x_kv, mask=mask)
            outputs.append(out)
            attentions.append(A)

        concat = np.concatenate(outputs, axis=-1)
        return concat @ self.WO, attentions


class LayerNorm:
    """
    LayerNorm normalizes each token independently over its feature dimension.
    This is why it works well for variable-length sequences and small batches.
    """
    def __init__(self, d_model, eps=1e-6):
        self.gamma = np.ones(d_model)
        self.beta = np.zeros(d_model)
        self.eps = eps

    def forward(self, x):
        m = x.mean(axis=-1, keepdims=True)
        s = x.std(axis=-1, keepdims=True)
        return self.gamma * (x - m) / (s + self.eps) + self.beta


class FFN:
    """
    Position-wise feed-forward network.

    Same weights are applied independently to each token.
    Expand -> ReLU -> compress.
    """
    def __init__(self, d_model, d_ff=None):
        d_ff = d_ff or 4 * d_model
        self.W1 = np.random.randn(d_model, d_ff) * np.sqrt(2.0 / d_model)
        self.b1 = np.zeros(d_ff)
        self.W2 = np.random.randn(d_ff, d_model) * np.sqrt(2.0 / d_ff)
        self.b2 = np.zeros(d_model)

    def forward(self, x):
        hidden = np.maximum(0, x @ self.W1 + self.b1)
        return hidden @ self.W2 + self.b2


class TransformerEncoderBlock:
    """
    Minimal encoder block:
      1. self-attention
      2. residual + layer norm
      3. FFN
      4. residual + layer norm
    """
    def __init__(self, d_model, num_heads, d_ff=None):
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FFN(d_model, d_ff)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)

    def forward(self, x, mask=None):
        z, As = self.attn.forward(x, mask=mask)
        x1 = self.norm1.forward(x + z)
        x2 = self.norm2.forward(x1 + self.ffn.forward(x1))
        return x2, As


print("Shared utilities loaded.")
print("  softmax, positional_encoding, AttentionHead, MultiHeadAttention")
print("  LayerNorm, FFN, TransformerEncoderBlock")


# %% [1] Corpus setup
corpus = [
    "i like cats",
    "you like dogs",
    "cats eat fish",
    "dogs chase cats",
    "i eat fish",
]

vocab = sorted(set(w for s in corpus for w in s.split()))
word_to_idx = {w: i for i, w in enumerate(vocab)}
idx_to_word = {i: w for w, i in word_to_idx.items()}
sequences = [[word_to_idx[w] for w in s.split()] for s in corpus]
VOCAB_SIZE = len(vocab)

print("\nVocabulary:", vocab)
print("Sequences:", sequences)

embeddings = np.random.randn(VOCAB_SIZE, D_MODEL) * 0.1

# Single attention head weights used for the first pedagogical demonstration.
WQ = np.random.randn(D_MODEL, D_K) * 0.1
WK = np.random.randn(D_MODEL, D_K) * 0.1
WV = np.random.randn(D_MODEL, D_K) * 0.1


# %% [2] Permutation-invariance problem
def simple_attention(X):
    """
    Basic self-attention with one head.
    Used to show that attention alone has no notion of order.
    """
    Q = X @ WQ
    K = X @ WK
    V = X @ WV
    A = softmax(Q @ K.T / np.sqrt(D_K))
    return A @ V, A


# Use tokens explicitly to avoid confusion with vocabulary ordering.
seq1_words = ["cats", "eat", "fish"]
seq2_words = ["fish", "eat", "cats"]

seq1 = [word_to_idx[w] for w in seq1_words]
seq2 = [word_to_idx[w] for w in seq2_words]

Z1, A1 = simple_attention(embeddings[seq1])
Z2, A2 = simple_attention(embeddings[seq2])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for ax, A, tok, title in [
    (axes[0], A1, seq1_words, "cats eat fish"),
    (axes[1], A2, seq2_words, "fish eat cats"),
]:
    sns.heatmap(
        A,
        ax=ax,
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".2f",
        xticklabels=tok,
        yticklabels=tok,
    )
    ax.set_title(f"WITHOUT positional encoding\n{title}")

plt.suptitle("Self-attention alone is order-blind")
plt.tight_layout()
plt.show()

# Compare representations after reordering back to same word order.
# Since no positional encoding is used, the same words receive the same outputs up to permutation.
Z2_reordered = Z2[[2, 1, 0]]
print(f"\nMean |Z1 - reordered(Z2)| WITHOUT PE: {np.abs(Z1 - Z2_reordered).mean():.6f}")
print("Expected: very close to zero. Same words, just permuted.")


# %% [3] Positional encoding
PE = positional_encoding(MAX_LEN, D_MODEL)
print(f"\nPE shape: {PE.shape} | range: [{PE.min():.2f}, {PE.max():.2f}]")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.heatmap(
    PE,
    ax=axes[0],
    cmap="RdBu_r",
    center=0,
    xticklabels=[f"d{i}" for i in range(D_MODEL)],
    yticklabels=[f"p{i}" for i in range(MAX_LEN)],
)
axes[0].set_title("Positional encoding matrix")

for d in [0, 1, 2, 4, 8]:
    axes[1].plot(
        range(MAX_LEN),
        PE[:, d],
        label=f"dim {d}",
        marker="o",
        ms=4,
    )

axes[1].set_title("Positional encoding curves\nDifferent periods per dimension")
axes[1].set_xlabel("Position")
axes[1].set_ylabel("PE value")
axes[1].legend()
plt.tight_layout()
plt.show()


def embed_with_pe(seq):
    """
    Token embedding + positional encoding.
    """
    return embeddings[seq] + positional_encoding(len(seq), D_MODEL)


Z1_pe, A1_pe = simple_attention(embed_with_pe(seq1))
Z2_pe, A2_pe = simple_attention(embed_with_pe(seq2))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for ax, A, tok, title in [
    (axes[0], A1_pe, seq1_words, "cats eat fish + PE"),
    (axes[1], A2_pe, seq2_words, "fish eat cats + PE"),
]:
    sns.heatmap(
        A,
        ax=ax,
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".2f",
        xticklabels=tok,
        yticklabels=tok,
    )
    ax.set_title(f"WITH positional encoding\n{title}")

plt.suptitle("With positional encoding, order becomes distinguishable")
plt.tight_layout()
plt.show()

Z2_pe_reordered = Z2_pe[[2, 1, 0]]
print(f"Mean |Z1 - reordered(Z2)| WITH PE: {np.abs(Z1_pe - Z2_pe_reordered).mean():.6f}")
print("Expected: no longer near zero. Same words in different positions are different.")


# %% [4] FFN demonstration
ffn = FFN(D_MODEL, D_FF)
Xt = np.random.randn(3, D_MODEL)
out = ffn.forward(Xt)

print("\nFFN demonstration")
print(f"FFN input:  {Xt.shape}")
print(f"FFN output: {out.shape}")
print(f"Hidden size: {D_FF} = 4 x {D_MODEL}")
print("Key idea: FFN preserves sequence length and d_model, but transforms each token non-linearly.")

# Visualize input vs FFN output
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

sns.heatmap(
    Xt.T,
    ax=axes[0],
    cmap="RdBu_r",
    center=0,
    xticklabels=[f"T{i}" for i in range(Xt.shape[0])],
    yticklabels=[f"d{i}" for i in range(D_MODEL)],
)
axes[0].set_title("Input tokens")

sns.heatmap(
    out.T,
    ax=axes[1],
    cmap="RdBu_r",
    center=0,
    xticklabels=[f"T{i}" for i in range(out.shape[0])],
    yticklabels=[f"d{i}" for i in range(D_MODEL)],
)
axes[1].set_title("After FFN")

plt.suptitle("FFN = token-wise non-linear transformation")
plt.tight_layout()
plt.show()


# %% [5] LayerNorm and residual connection
ln = LayerNorm(D_MODEL)

Xr = np.random.randn(3, D_MODEL) * 5 + 10
Xn = ln.forward(Xr)

print("\nLayerNorm demonstration")
print("Before LN token means:", Xr.mean(-1).round(2))
print("After  LN token means:", Xn.mean(-1).round(4))
print("Before LN token stds: ", Xr.std(-1).round(2))
print("After  LN token stds: ", Xn.std(-1).round(4))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

ffn2 = FFN(D_MODEL, D_FF)
ln2 = LayerNorm(D_MODEL)

X_in = np.random.randn(5, D_MODEL) * 3
residual = X_in + ffn2.forward(X_in)
normed = ln2.forward(residual)

for ax, M, title in [
    (axes[0], X_in, "Input x"),
    (axes[1], residual, "x + FFN(x)\nResidual add"),
    (axes[2], normed, "LayerNorm(x + FFN(x))"),
]:
    sns.heatmap(
        M.T,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        xticklabels=[f"T{i}" for i in range(M.shape[0])],
        yticklabels=[f"d{i}" for i in range(D_MODEL)],
    )
    ax.set_title(f"{title}\nmean={M.mean():.2f}, std={M.std():.2f}")

plt.suptitle("Residual preserves information | LayerNorm stabilizes scale")
plt.tight_layout()
plt.show()


# %% [6] Full encoder block demonstration
print("\nFull encoder block demonstration")

encoder_block = TransformerEncoderBlock(D_MODEL, NUM_HEADS, D_FF)

seq_words = ["dogs", "chase", "cats"]
seq = [word_to_idx[w] for w in seq_words]

X = embed_with_pe(seq)
Y, attentions = encoder_block.forward(X)

print(f"Input with PE: {X.shape}")
print(f"Output encoder block: {Y.shape}")
print(f"Number of attention heads: {len(attentions)}")

# Visualize first attention head
plt.figure(figsize=(6, 5))
sns.heatmap(
    attentions[0],
    cmap="YlOrRd",
    vmin=0,
    vmax=1,
    annot=True,
    fmt=".2f",
    xticklabels=seq_words,
    yticklabels=seq_words,
)
plt.title("Encoder self-attention, head 0")
plt.xlabel("Keys")
plt.ylabel("Queries")
plt.tight_layout()
plt.show()


# %% [synthesis] Final summary
print(
    "\nWHAT YOU BUILT AND TESTED:\n"
    "  1. Self-attention alone is order-blind.\n"
    "  2. Positional encoding injects token order into the model.\n"
    "  3. FFN adds token-wise non-linearity while preserving shape.\n"
    "  4. Residual connections preserve information flow.\n"
    "  5. LayerNorm stabilizes the scale of token representations.\n"
    "  6. Together, these components form a Transformer encoder block.\n"
)

print("Expected figures:")
print("  1. attention without positional encoding")
print("  2. positional encoding matrix and curves")
print("  3. attention with positional encoding")
print("  4. FFN input/output heatmaps")
print("  5. residual + LayerNorm heatmaps")
print("  6. encoder block attention heatmap")

print("\nSpyder note:")
print("  If plots do not appear, run '%matplotlib qt' in the Spyder console and relaunch.")
