#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chapter 6: Full Transformer + HuggingFace Comparison
Corrected Spyder version

How to use in Spyder:
  F5           : run the whole script
  Ctrl+Enter   : run the current cell (# %% delimiter)
  Plots appear either in the Plots panel or in external windows depending
  on Spyder's graphics backend.

Recommended Spyder setting:
  Tools > Preferences > IPython console > Graphics > Backend = Automatic or Qt5

Important corrections in this version:
  1. MiniEncoder.forward now correctly applies all encoder blocks.
  2. MultiHeadAttention.forward no longer calls each head twice.
  3. plt.ion() is enabled for more reliable Spyder plotting.
  4. Safer handling of unknown / empty token sequences.
"""

# ================================================================
# CONFIGURATION — all parameters here, safe to change
# ================================================================
D_MODEL        = 16
NUM_HEADS      = 2
D_K            = D_MODEL // NUM_HEADS
NUM_LAYERS_ENC = 2
NUM_LAYERS_DEC = 2
N_EPOCHS_TRAIN = 100
LR_TRAIN       = 0.05

# ================================================================
# IMPORTS
# ================================================================
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA

np.random.seed(42)
plt.style.use("seaborn-v0_8-whitegrid")
plt.ion()  # Helps Spyder display plots interactively


# %% [shared] Utility functions and classes
# ----------------------------------------------------------------
# These classes are shared across all TPs.
# Reading the >> WHY comments gives a full understanding of every
# architectural choice made in the Transformer.
# ----------------------------------------------------------------

def softmax(x):
    """Stable softmax along last axis."""
    # >> WHY subtract max? Numerical stability — prevents exp() overflow.
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def positional_encoding(max_len, d_model):
    """Sinusoidal positional encoding."""
    # >> WHY sinusoids? Bounded in [-1,1], deterministic, encodes relative distances.
    PE = np.zeros((max_len, d_model))
    pos = np.arange(max_len).reshape(-1, 1)
    i = np.arange(d_model // 2).reshape(1, -1)
    ang = pos / (10000 ** (2 * i / d_model))
    PE[:, 0::2] = np.sin(ang)
    PE[:, 1::2] = np.cos(ang)
    return PE


class AttentionHead:
    """One attention head with its own WQ, WK, WV."""

    def __init__(self, d_model, d_k):
        # Xavier-like initialization
        s = np.sqrt(1.0 / d_model)
        self.WQ = np.random.randn(d_model, d_k) * s
        self.WK = np.random.randn(d_model, d_k) * s
        self.WV = np.random.randn(d_model, d_k) * s

    def forward(self, x_q, x_kv=None, mask=None):
        """
        x_q  : query sequence, shape (Tq, d_model)
        x_kv : key/value sequence, shape (Tk, d_model). If None, self-attention.
        mask : optional attention mask added to scores.
        """
        xkv = x_kv if x_kv is not None else x_q

        Q = x_q @ self.WQ
        K = xkv @ self.WK
        V = xkv @ self.WV

        # >> WHY divide by sqrt(d_k)? Prevents softmax saturation.
        S = Q @ K.T / np.sqrt(self.WQ.shape[1])

        if mask is not None:
            S = S + mask  # -inf positions receive zero probability after softmax

        A = softmax(S)
        return A @ V, A


class MultiHeadAttention:
    """Multi-head attention: several independent heads, concat, output projection."""

    def __init__(self, d_model, num_heads):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_k = d_model // num_heads
        self.heads = [AttentionHead(d_model, self.d_k) for _ in range(num_heads)]
        self.WO = np.random.randn(d_model, d_model) * np.sqrt(1.0 / d_model)

    def forward(self, x, x_kv=None, mask=None):
        # Corrected: call each head only once, store both output and attention matrix.
        outs = []
        As = []
        for h in self.heads:
            out_h, A_h = h.forward(x, x_kv=x_kv, mask=mask)
            outs.append(out_h)
            As.append(A_h)

        concat = np.concatenate(outs, axis=-1)
        return concat @ self.WO, As


class LayerNorm:
    """Layer normalization over feature dimension."""

    def __init__(self, d_model, eps=1e-6):
        self.gamma = np.ones(d_model)
        self.beta = np.zeros(d_model)
        self.eps = eps

    def forward(self, x):
        # >> WHY LN not BatchNorm? LN normalises per token and works with batch=1.
        m = x.mean(axis=-1, keepdims=True)
        s = x.std(axis=-1, keepdims=True)
        return self.gamma * (x - m) / (s + self.eps) + self.beta


class FFN:
    """Position-wise feed-forward network."""

    def __init__(self, d_model, d_ff=None):
        # >> WHY d_ff=4*d_model? Convention from original Transformer paper.
        d_ff = d_ff or 4 * d_model
        self.W1 = np.random.randn(d_model, d_ff) * np.sqrt(2.0 / d_model)
        self.b1 = np.zeros(d_ff)
        self.W2 = np.random.randn(d_ff, d_model) * np.sqrt(2.0 / d_ff)
        self.b2 = np.zeros(d_model)

    def forward(self, x):
        # >> WHY ReLU? Without non-linearity, stacked linear layers collapse to one.
        h = np.maximum(0, x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2


class TransformerEncoderBlock:
    """Encoder block: self-attention, residual+norm, FFN, residual+norm."""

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


# %% [1] Corpus
# ----------------------------------------------------------------
# Small toy corpus. The goal is pedagogical, not performance.
# ----------------------------------------------------------------
corpus = [
    "Le chat dort sur le canape.",
    "Le chien poursuit le chat.",
    "La pluie tombe sur le jardin.",
    "L oiseau chante le matin.",
    "Les enfants jouent dans le parc.",
]


def tokenize(t):
    """Very simple tokenizer for the toy corpus."""
    return re.sub(r"[^a-z'\s]+", "", t.lower()).split()


all_words = sorted(set(w for s in corpus for w in tokenize(s)))
word_to_idx = {w: i + 1 for i, w in enumerate(all_words)}
word_to_idx["<PAD>"] = 0
idx_to_word = {i: w for w, i in word_to_idx.items()}

VOCAB_SIZE = len(word_to_idx)
sequences = [[word_to_idx[w] for w in tokenize(s)] for s in corpus]

print(f"Vocabulary: {VOCAB_SIZE} tokens")
print("Vocabulary words:", all_words)


# %% [2] Mini encoder + decoder
# ----------------------------------------------------------------
# Mini full Transformer: encoder + decoder.
# This is a pedagogical implementation, not a production model.
# ----------------------------------------------------------------

class EncoderBlock:
    def __init__(self, d, nh):
        self.mha = MultiHeadAttention(d, nh)
        self.ffn = FFN(d)
        self.n1 = LayerNorm(d)
        self.n2 = LayerNorm(d)

    def forward(self, x):
        z, _ = self.mha.forward(x)
        x = self.n1.forward(x + z)
        x = self.n2.forward(x + self.ffn.forward(x))
        return x


class MiniEncoder:
    def __init__(self, vs, d, nh, nl=NUM_LAYERS_ENC):
        self.emb = np.random.randn(vs, d) * np.sqrt(1.0 / d)
        self.PE = positional_encoding(50, d)
        self.blocks = [EncoderBlock(d, nh) for _ in range(nl)]

    def forward(self, seq):
        # Safety: reject empty sequences clearly.
        if len(seq) == 0:
            raise ValueError("MiniEncoder.forward received an empty sequence.")

        x = self.emb[seq] + self.PE[:len(seq)]

        # Corrected indentation: all blocks are now applied.
        for b in self.blocks:
            x = b.forward(x)

        return x


class DecoderBlock:
    # >> WHY three sub-layers?
    # (1) causal self-attention, (2) cross-attention to encoder, (3) FFN.
    def __init__(self, d, nh):
        self.masked_attn = MultiHeadAttention(d, nh)
        self.cross_attn = MultiHeadAttention(d, nh)
        self.ffn = FFN(d)
        self.n1 = LayerNorm(d)
        self.n2 = LayerNorm(d)
        self.n3 = LayerNorm(d)

    def forward(self, x, enc_out):
        T = x.shape[0]

        # Causal mask: token t cannot attend to tokens > t.
        mask = np.triu(np.ones((T, T)) * (-np.inf), k=1)

        z, _ = self.masked_attn.forward(x, mask=mask)
        x = self.n1.forward(x + z)

        z, _ = self.cross_attn.forward(x, x_kv=enc_out)
        x = self.n2.forward(x + z)

        x = self.n3.forward(x + self.ffn.forward(x))
        return x


class MiniDecoder:
    def __init__(self, vs, d, nh, nl=NUM_LAYERS_DEC):
        self.emb = np.random.randn(vs, d) * np.sqrt(1.0 / d)
        self.PE = positional_encoding(50, d)
        self.blocks = [DecoderBlock(d, nh) for _ in range(nl)]
        self.W_out = np.random.randn(d, vs) * np.sqrt(1.0 / d)
        self.b_out = np.zeros(vs)

    def forward(self, tgt, enc_out):
        if len(tgt) == 0:
            raise ValueError("MiniDecoder.forward received an empty target sequence.")

        x = self.emb[tgt] + self.PE[:len(tgt)]
        for b in self.blocks:
            x = b.forward(x, enc_out)

        logits = x @ self.W_out + self.b_out
        return softmax(logits)


class MiniTransformer:
    def __init__(self, vs, d, nh):
        self.encoder = MiniEncoder(vs, d, nh, NUM_LAYERS_ENC)
        self.decoder = MiniDecoder(vs, d, nh, NUM_LAYERS_DEC)

    def forward(self, src, tgt):
        enc_out = self.encoder.forward(src)
        probs = self.decoder.forward(tgt, enc_out)
        return probs, enc_out


tf = MiniTransformer(VOCAB_SIZE, D_MODEL, NUM_HEADS)
src = sequences[0]
tgt = sequences[0][:3]
probs, enc_out = tf.forward(src, tgt)

print(f"enc_out: {enc_out.shape}  probs: {probs.shape}")
print(f"Row sums: {probs.sum(1).round(3)}  <- must all equal 1")


# %% [3] Cross-attention visualisation
# ----------------------------------------------------------------
# The decoder reads the encoder through cross-attention.
# The heatmap shows which source tokens are attended to by target tokens.
# ----------------------------------------------------------------

db = tf.decoder.blocks[0]
tgt_emb = tf.decoder.emb[tgt] + tf.decoder.PE[:len(tgt)]
h = db.cross_attn.heads[0]
_, cross_A = h.forward(tgt_emb, x_kv=enc_out)

src_tok = tokenize(corpus[0])
tgt_tok = [idx_to_word.get(i, "?") for i in tgt]

plt.figure(figsize=(10, 5))
sns.heatmap(
    cross_A,
    cmap="YlOrRd",
    vmin=0,
    vmax=1,
    annot=True,
    fmt=".2f",
    xticklabels=src_tok,
    yticklabels=tgt_tok,
)
plt.title("Cross-Attention: decoder Q x encoder K\nDecoder reads source here")
plt.xlabel("Source")
plt.ylabel("Target")
plt.tight_layout()
plt.show()


# %% [4] HuggingFace comparison note
# ----------------------------------------------------------------
# Uncomment only after installing:
#   pip install transformers torch sentencepiece
# ----------------------------------------------------------------

print("HuggingFace code -- uncomment after: pip install transformers torch sentencepiece")
print()

# from transformers import AutoTokenizer, AutoModel
# import torch
#
# tokenizer = AutoTokenizer.from_pretrained("camembert-base")
# model_hf = AutoModel.from_pretrained("camembert-base")
#
# def get_repr(text):
#     inp = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
#     with torch.no_grad():
#         out = model_hf(**inp)
#     # Remove special tokens and average token representations.
#     return out.last_hidden_state[0, 1:-1].mean(0).numpy()
#
# reprs_hf = np.array([get_repr(s) for s in corpus])
# sim_hf = cosine_sim(reprs_hf)
#
# plt.figure(figsize=(7, 5))
# sns.heatmap(sim_hf, cmap="RdYlGn", vmin=-1, vmax=1, annot=True, fmt=".2f",
#             xticklabels=[f"S{i+1}" for i in range(len(corpus))],
#             yticklabels=[s[:22] + "..." for s in corpus])
# plt.title("Cosine similarity with CamemBERT representations")
# plt.tight_layout()
# plt.show()

print("Key insight: SAME general architecture. Pre-training makes representations rich.")


# %% [5] Training the mini-Transformer
# ----------------------------------------------------------------
# This is intentionally simple and slow: numerical gradients are used only
# on the final decoder output layer. This demonstrates optimization without
# implementing full backpropagation.
# ----------------------------------------------------------------

def cross_entropy_seq(probs, targets):
    """Mean token-level cross entropy."""
    L = min(len(targets), probs.shape[0])
    return -np.mean([np.log(probs[t, targets[t]] + 1e-9) for t in range(L)])


def train_transformer(model, src_seqs, tgt_seqs, n_epochs=N_EPOCHS_TRAIN, lr=LR_TRAIN):
    losses = []
    eps = 1e-5

    for epoch in range(n_epochs):
        epoch_loss = 0.0

        for src, tgt in zip(src_seqs, tgt_seqs):
            # Teacher forcing:
            # input  = sentence without last token
            # target = sentence without first token
            tgt_in = tgt[:-1] if len(tgt) > 1 else tgt
            tgt_out = tgt[1:] if len(tgt) > 1 else tgt

            probs, _ = model.forward(src, tgt_in)
            epoch_loss += cross_entropy_seq(probs, tgt_out)

            # Numerical gradient only for W_out and b_out.
            for param in [model.decoder.W_out, model.decoder.b_out]:
                grad = np.zeros_like(param)
                it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])

                while not it.finished:
                    ix = it.multi_index
                    orig = param[ix]

                    param[ix] = orig + eps
                    lp = cross_entropy_seq(model.forward(src, tgt_in)[0], tgt_out)

                    param[ix] = orig - eps
                    lm = cross_entropy_seq(model.forward(src, tgt_in)[0], tgt_out)

                    grad[ix] = (lp - lm) / (2 * eps)
                    param[ix] = orig
                    it.iternext()

                param -= lr * grad

        avg = epoch_loss / len(src_seqs)
        losses.append(avg)

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch + 1}/{n_epochs}  Loss: {avg:.4f}")

    return losses


print(f"Training: {N_EPOCHS_TRAIN} epochs, lr={LR_TRAIN}")
losses_tf = train_transformer(tf, sequences, sequences)

plt.figure(figsize=(8, 4))
plt.plot(losses_tf, color="purple")
plt.xlabel("Epoch")
plt.ylabel("CE Loss")
plt.title(f"Mini-Transformer training (lr={LR_TRAIN})")
plt.grid(True)
plt.tight_layout()
plt.show()


# %% [8] Comparative analysis: cosine similarity + 2D PCA
# ----------------------------------------------------------------
# We represent each sentence by averaging encoder token representations.
# With random / weakly trained weights, clusters are mostly arbitrary.
# With a pretrained model, semantic clusters would be meaningful.
# ----------------------------------------------------------------

def cosine_sim(M):
    n = np.linalg.norm(M, axis=1, keepdims=True) + 1e-8
    return (M / n) @ (M / n).T


reprs_mini = np.array([tf.encoder.forward(s).mean(axis=0) for s in sequences])
sim_mini = cosine_sim(reprs_mini)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(
    sim_mini,
    ax=axes[0],
    cmap="RdYlGn",
    vmin=-1,
    vmax=1,
    annot=True,
    fmt=".2f",
    xticklabels=[f"S{i + 1}" for i in range(len(corpus))],
    yticklabels=[s[:22] + "..." for s in corpus],
)
axes[0].set_title("Cosine similarity\nmini-Transformer")

pca = PCA(n_components=2)
coords = pca.fit_transform(reprs_mini)
colors = ["steelblue", "tomato", "seagreen", "orange", "purple"]

for i, (x, y) in enumerate(coords):
    axes[1].scatter(x, y, color=colors[i], s=120, zorder=3)
    axes[1].annotate(
        f"S{i + 1}: {corpus[i][:18]}...",
        (x, y),
        textcoords="offset points",
        xytext=(8, 5),
        fontsize=8,
    )

axes[1].set_title("2D PCA of sentence representations")
axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
axes[1].grid(True)

plt.tight_layout()
plt.show()

print("Random or weakly trained weights -> weak semantic clustering.")
print("Pre-trained model -> semantically meaningful clustering.")


# %% [9] Qualitative evaluation on new sentences
# ----------------------------------------------------------------
# We encode new sentences using only known vocabulary.
# Unknown words are ignored.
# ----------------------------------------------------------------

test_sentences = [
    "Le chat chasse la souris.",
    "Les oiseaux volent dans le ciel.",
]


def encode_new(enc, text):
    tokens = [word_to_idx.get(w, 0) for w in tokenize(text)]
    tokens = [t for t in tokens if t > 0]

    if not tokens:
        return None

    return enc.forward(tokens).mean(axis=0)


print("Most similar corpus sentence for each test sentence:")

for test in test_sentences:
    repr_t = encode_new(tf.encoder, test)

    if repr_t is None:
        print(f"  '{test}' -> no known tokens")
        continue

    sims = []
    for i, (sentence, repr_c) in enumerate(zip(corpus, reprs_mini)):
        sim = np.dot(repr_t, repr_c) / (
            np.linalg.norm(repr_t) * np.linalg.norm(repr_c) + 1e-8
        )
        sims.append((sim, i, sentence))

    sims = sorted(sims, reverse=True)

    print(f"\nTest: '{test}'")
    for sim, idx, corp in sims[:3]:
        print(f"  sim={sim:.3f}  '{corp}'")

print("\nWith random / weakly trained weights: often quasi-random.")
print("With CamemBERT: expected to be semantically meaningful.")


# %% [10] Spyder plotting help
# ----------------------------------------------------------------
print("\nIf plots do not appear in Spyder:")
print("  1. Tools > Preferences > IPython console > Graphics")
print("  2. Set Backend to Automatic or Qt5")
print("  3. In the console, you can also run: %matplotlib qt")
print("  4. Then rerun this script")
