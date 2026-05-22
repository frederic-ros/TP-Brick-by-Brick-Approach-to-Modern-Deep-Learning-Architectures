#!/usr/bin/env python3
"""
TP2 — Chapter 3: Complete Encoder Block + Ablations — corrected Spyder version

How to use in Spyder:
  F5           : run the whole script
  Ctrl+Enter   : run the current cell (# %% delimiter)
  Plots appear in the Plots panel or external window depending on Spyder backend.

If plots do not appear:
  In Spyder console, run:
      %matplotlib qt
  then relaunch the script.

Pedagogical goal:
  Build and inspect a complete Transformer encoder block.
  Then test what happens when key components are removed:
    - residual connections
    - LayerNorm
    - individual attention heads
  Finally, stack several layers and observe how depth changes representations.
"""

# ================================================================
# CONFIGURATION — all parameters here, safe to change
# ================================================================
D_MODEL = 16
NUM_HEADS = 2
D_K = D_MODEL // NUM_HEADS
D_FF = 4 * D_MODEL
MAX_LEN = 10
NUM_LAYERS_DEMO = 4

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

def softmax(x):
    """
    Stable softmax.
    """
    x = np.asarray(x)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / (e.sum(axis=-1, keepdims=True) + 1e-12)


def positional_encoding(max_len, d_model):
    """
    Sinusoidal positional encoding.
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

    Corrected:
      each head is computed once only.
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
    LayerNorm per token.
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
    Complete encoder block:
      self-attention -> add & norm -> FFN -> add & norm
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


# %% [1] Setup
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

PE = positional_encoding(MAX_LEN, D_MODEL)
embeddings = np.random.randn(VOCAB_SIZE, D_MODEL) * np.sqrt(1.0 / D_MODEL)

print("\nVocabulary:", vocab)


class TraceableEncoderBlock(TransformerEncoderBlock):
    """
    Encoder block with intermediate traces for visualization.
    """
    def forward_with_traces(self, x, mask=None):
        traces = {"input": x.copy()}

        z, As = self.attn.forward(x, mask=mask)
        traces["attention_output"] = z.copy()
        traces["after_attention_add"] = (x + z).copy()

        x1 = self.norm1.forward(x + z)
        traces["after_norm1"] = x1.copy()

        f = self.ffn.forward(x1)
        traces["ffn_output"] = f.copy()
        traces["after_ffn_add"] = (x1 + f).copy()

        x2 = self.norm2.forward(x1 + f)
        traces["after_norm2"] = x2.copy()

        return x2, As, traces


block = TraceableEncoderBlock(D_MODEL, NUM_HEADS, D_FF)

print("\nShape checks:")
for phrase, seq in zip(corpus, sequences):
    X = embeddings[seq] + PE[:len(seq)]
    out, _ = block.forward(X)
    ok = "OK" if X.shape == out.shape else "FAIL"
    print(f"  {phrase:<18}: {X.shape} -> {out.shape}  {ok}")


# %% [2] Information flow through the block
seq0 = sequences[0]
tokens = corpus[0].split()
X0 = embeddings[seq0] + PE[:len(seq0)]

_, As0, traces = block.forward_with_traces(X0)

# Select a readable subset of traces for one figure.
trace_names = [
    "input",
    "attention_output",
    "after_attention_add",
    "after_norm1",
    "ffn_output",
    "after_ffn_add",
    "after_norm2",
]

fig, axes = plt.subplots(1, len(trace_names), figsize=(4.0 * len(trace_names), 5))

for ax, name in zip(axes, trace_names):
    M = traces[name]
    sns.heatmap(
        M.T,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        xticklabels=tokens,
        yticklabels=[f"d{i}" for i in range(D_MODEL)] if ax is axes[0] else [],
    )
    ax.set_title(name.replace("_", " "), fontsize=9)
    ax.set_xticklabels(tokens, rotation=30, ha="right", fontsize=9)

plt.suptitle("Information flow through one encoder block — " + corpus[0])
plt.tight_layout()
plt.show()

print(f"\nAfter norm1: mean={traces['after_norm1'].mean():.3f}, std={traces['after_norm1'].std():.3f}")
print(f"After norm2: mean={traces['after_norm2'].mean():.3f}, std={traces['after_norm2'].std():.3f}")

# Visualize attention head 0
plt.figure(figsize=(6, 5))
sns.heatmap(
    As0[0],
    cmap="YlOrRd",
    vmin=0,
    vmax=1,
    annot=True,
    fmt=".2f",
    xticklabels=tokens,
    yticklabels=tokens,
)
plt.title("Encoder self-attention, head 0")
plt.xlabel("Keys")
plt.ylabel("Queries")
plt.tight_layout()
plt.show()


# %% [2b] Comparative attention across sentences
# ----------------------------------------------------------------------
# The TP énoncé Step 4 ("Comparative Analysis Across Sentences")
# asks to display attention patterns for every sentence side by side,
# and in particular to compare the attention received by the token
# 'cats' in "I like cats" vs "Dogs chase cats". This block does that
# for the trained encoder block.
# ----------------------------------------------------------------------

# Attention heatmaps: one column per sentence, one row per head.
fig, axes = plt.subplots(
    NUM_HEADS,
    len(sequences),
    figsize=(3.8 * len(sequences), 3.8 * NUM_HEADS),
    squeeze=False,
)

attention_per_sentence = []
for j, seq in enumerate(sequences):
    tokens_j = corpus[j].split()
    X_j = embeddings[seq] + PE[:len(seq)]
    _, As_j, _ = block.forward_with_traces(X_j)
    attention_per_sentence.append(As_j)

    for h, A_h in enumerate(As_j):
        ax = axes[h, j]
        sns.heatmap(
            A_h,
            ax=ax,
            cmap="YlOrRd",
            vmin=0,
            vmax=1,
            annot=True,
            fmt=".2f",
            xticklabels=tokens_j,
            yticklabels=tokens_j,
            cbar=False,
        )
        ax.set_title(f"head {h} | {corpus[j]}", fontsize=9)
        ax.set_xticklabels(tokens_j, rotation=30, ha="right", fontsize=9)

plt.suptitle("Attention patterns across every sentence")
plt.tight_layout()
plt.show()


# Focus: how does 'cats' get attended in different contexts?
# 'cats' appears in sentences 0 ("i like cats"), 2 ("cats eat fish"),
# and 3 ("dogs chase cats").
cats_idx = word_to_idx["cats"]

print(
    "\nAttention received by 'cats' across the sentences where it appears."
    "\nFor each sentence: which tokens (rows = queries) attend most to 'cats'?"
)
for j, seq in enumerate(sequences):
    if cats_idx not in seq:
        continue
    col_idx = seq.index(cats_idx)
    tokens_j = corpus[j].split()
    # Average over heads for a single readable number per query position
    A_mean = np.mean(attention_per_sentence[j], axis=0)
    received_by_cats_col = A_mean[:, col_idx]
    print(f"\n  Sentence: '{corpus[j]}' (cats is at position {col_idx})")
    for q_pos, w in enumerate(tokens_j):
        print(f"    query '{w:8s}' -> cats : {received_by_cats_col[q_pos]:.3f}")

print(
    "\nNote: with untrained random weights the differences are modest, but"
    "\nthe shape of these attention rows is exactly what a fine-tuning loop"
    "\nwould shape into syntactic patterns (e.g., the subject row pointing"
    "\nmuch more strongly to its verb)."
)


# %% [3] Ablation experiments
class BlockNoResidual(TraceableEncoderBlock):
    """
    Removes residual paths.
    This tests why x + sublayer(x) is important.
    """
    def forward(self, x, mask=None):
        z, As = self.attn.forward(x, mask=mask)
        x1 = self.norm1.forward(z)
        x2 = self.norm2.forward(self.ffn.forward(x1))
        return x2, As


class BlockNoLayerNorm(TraceableEncoderBlock):
    """
    Removes LayerNorm.
    This tests scale explosion / instability.
    """
    def forward(self, x, mask=None):
        z, As = self.attn.forward(x, mask=mask)
        x1 = x + z
        x2 = x1 + self.ffn.forward(x1)
        return x2, As


def ablate_head(blk, head_idx, x):
    """
    Temporarily zero one attention head, run forward, then restore it.
    """
    h = blk.attn.heads[head_idx]

    WQ_s = h.WQ.copy()
    WK_s = h.WK.copy()
    WV_s = h.WV.copy()

    h.WQ[:] = 0
    h.WK[:] = 0
    h.WV[:] = 0

    out, _ = blk.forward(x)

    h.WQ[:] = WQ_s
    h.WK[:] = WK_s
    h.WV[:] = WV_s

    return out


X_t = embeddings[sequences[0]] + PE[:len(sequences[0])]

out_ref, _ = block.forward(X_t)
ref_norm = np.linalg.norm(out_ref)

b_no_residual = BlockNoResidual(D_MODEL, NUM_HEADS, D_FF)
b_no_ln = BlockNoLayerNorm(D_MODEL, NUM_HEADS, D_FF)

out_no_residual, _ = b_no_residual.forward(X_t)
out_no_ln, _ = b_no_ln.forward(X_t)
out_head0 = ablate_head(block, 0, X_t)
out_head1 = ablate_head(block, 1, X_t)

ablation_rows = []

for name, out in [
    ("Normal", out_ref),
    ("No residual", out_no_residual),
    ("No LayerNorm", out_no_ln),
    ("Head 0 ablated", out_head0),
    ("Head 1 ablated", out_head1),
]:
    diff = np.linalg.norm(out - out_ref)
    impact = diff / max(ref_norm, 1e-8) * 100
    norm = np.linalg.norm(out)
    ablation_rows.append((name, norm, diff, impact))
    print(f"  {name:<20} norm={norm:.3f}  diff={diff:.3f}  impact={impact:.1f}%")

# Plot ablation impacts.
names = [r[0] for r in ablation_rows]
impacts = [r[3] for r in ablation_rows]

plt.figure(figsize=(9, 4))
plt.bar(names, impacts)
plt.xticks(rotation=25, ha="right")
plt.ylabel("Impact vs normal output (%)")
plt.title("Ablation impact on encoder block output")
plt.tight_layout()
plt.show()


# %% [4] Multi-layer stacking
class MultiLayerEncoder:
    """
    Stack several encoder blocks.

    Corrected:
      return happens after all blocks, not inside the loop.
    """
    def __init__(self, vocab_size, d_model, num_heads, num_layers, max_len=MAX_LEN):
        self.emb = np.random.randn(vocab_size, d_model) * np.sqrt(1.0 / d_model)
        self.PE = positional_encoding(max_len, d_model)
        self.blocks = [
            TransformerEncoderBlock(d_model, num_heads)
            for _ in range(num_layers)
        ]

    def forward(self, seq, return_all=False):
        x = self.emb[seq] + self.PE[:len(seq)]
        states = [x.copy()]

        for b in self.blocks:
            x, _ = b.forward(x)
            states.append(x.copy())

        if return_all:
            return x, states

        return x


print(f"\nEffect of depth up to {NUM_LAYERS_DEMO} layers:")

depths = []
norms = []
distances = []

for nl in range(1, NUM_LAYERS_DEMO + 1):
    enc = MultiLayerEncoder(VOCAB_SIZE, D_MODEL, NUM_HEADS, nl)
    out, states = enc.forward(sequences[2], return_all=True)
    Xi = states[0]

    norm = np.linalg.norm(out)
    dist = np.linalg.norm(out - Xi)

    depths.append(nl)
    norms.append(norm)
    distances.append(dist)

    print(f"  {nl} layer(s): norm={norm:.3f}  dist_input={dist:.3f}")

plt.figure(figsize=(8, 4))
plt.plot(depths, norms, marker="o", label="output norm")
plt.plot(depths, distances, marker="s", label="distance from input")
plt.xlabel("Number of encoder layers")
plt.ylabel("Value")
plt.title("Effect of stacking encoder layers")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# %% [5] Layer-by-layer visualization for one encoder
enc = MultiLayerEncoder(VOCAB_SIZE, D_MODEL, NUM_HEADS, NUM_LAYERS_DEMO)
_, states = enc.forward(sequences[2], return_all=True)

tokens_depth = corpus[2].split()

fig, axes = plt.subplots(1, len(states), figsize=(4 * len(states), 5))

for idx, (ax, state) in enumerate(zip(axes, states)):
    sns.heatmap(
        state.T,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        xticklabels=tokens_depth,
        yticklabels=[f"d{i}" for i in range(D_MODEL)] if idx == 0 else [],
    )
    title = "Input + PE" if idx == 0 else f"After layer {idx}"
    ax.set_title(title)
    ax.set_xticklabels(tokens_depth, rotation=30, ha="right")

plt.suptitle("Representation evolution across stacked encoder layers")
plt.tight_layout()
plt.show()


# %% [synthesis] Final summary
print(
    "\nWHAT YOU BUILT AND TESTED:\n"
    "  1. A complete Transformer encoder block.\n"
    "  2. Intermediate traces: attention, residual add, LayerNorm, FFN.\n"
    "  3. Ablations: removing residuals, removing LayerNorm, removing one attention head.\n"
    "  4. Multi-layer stacking: deeper blocks progressively transform representations.\n"
    "\n"
    "Main takeaway:\n"
    "  A Transformer block is not only attention. Its stability comes from the full recipe:\n"
    "  attention + residual connections + LayerNorm + FFN.\n"
)

print("Expected figures:")
print("  1. information flow through one encoder block")
print("  2. encoder attention head heatmap")
print("  3. ablation impact bar chart")
print("  4. depth effect line plot")
print("  5. layer-by-layer representation heatmaps")

print("\nSpyder note:")
print("  If plots do not appear, run '%matplotlib qt' in the Spyder console and relaunch.")
