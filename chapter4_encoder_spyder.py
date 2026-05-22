#!/usr/bin/env python3
"""
Chapter 4: Full Transformer Encoder (BERT-style) — corrected Spyder version

How to use in Spyder:
  F5           : run the whole script
  Ctrl+Enter   : run the current cell (# %% delimiter)
  Plots appear in the Plots panel or external window depending on Spyder backend.

If plots do not appear:
  In Spyder console, run:
      %matplotlib qt
  then relaunch the script.

Pedagogical goal:
  Build a minimal encoder-only Transformer (BERT-style) with numpy.
  Understand bidirectional self-attention, stacked encoder blocks, sentence
  representations, similarity, and the encoder/decoder masking difference.
"""

# ================================================================
# CONFIGURATION — all parameters here, safe to change
# ================================================================
D_MODEL    = 16   # embedding dimension
NUM_HEADS  = 2    # attention heads; D_MODEL must be divisible by NUM_HEADS
D_K        = D_MODEL // NUM_HEADS
D_FF       = 4 * D_MODEL
NUM_LAYERS = 3    # encoder depth; BERT-base has 12
SEQ_LEN    = 5
MAX_LEN    = 10

# ================================================================
# Imports
# ================================================================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

np.random.seed(42)
plt.style.use("seaborn-v0_8-whitegrid")
plt.ion()  # helps Spyder display plots interactively


# %% [1] Corpus and vocabulary
# ----------------------------------------------------------------
# The corpus is intentionally tiny. The goal is not performance but visibility:
# every token, attention matrix, and representation can be inspected.
# ----------------------------------------------------------------

corpus = [
    "le chat mange la souris",
    "le chien mange la viande",
    "la souris mange le fromage",
    "le chat aime la viande",
    "le chien aime le chat",
]

labels = [0, 1, 2, 0, 1]  # 0=cat sentence, 1=dog sentence, 2=other

all_words = sorted(set(w for s in corpus for w in s.split()))
word_to_idx = {w: i for i, w in enumerate(all_words)}
idx_to_word = {i: w for w, i in word_to_idx.items()}

VOCAB_SIZE = len(word_to_idx)
sequences = [[word_to_idx[w] for w in s.split()] for s in corpus]

print("Corpus loaded.")
print(f"Vocabulary size: {VOCAB_SIZE}")
print("Vocabulary:", all_words)
print("Sequences:", sequences)


# %% [shared] Utility functions and classes
# ----------------------------------------------------------------
# These building blocks are the basis of a Transformer encoder.
# ----------------------------------------------------------------

def softmax(x):
    """
    Stable softmax.
    Works for vectors or matrices.
    """
    x = np.asarray(x)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / (e.sum(axis=-1, keepdims=True) + 1e-12)


def positional_encoding(max_len, d_model):
    """
    Sinusoidal positional encoding from the original Transformer paper.
    It injects token position information into otherwise order-free attention.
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
    One attention head with its own WQ, WK, WV matrices.
    Different heads can learn different relationship types.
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
    Multi-head attention:
      - compute several attention heads independently
      - concatenate their outputs
      - project back to d_model
    """
    def __init__(self, d_model, num_heads):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_k = d_model // num_heads
        self.heads = [AttentionHead(d_model, self.d_k) for _ in range(num_heads)]
        self.WO = np.random.randn(d_model, d_model) * np.sqrt(1.0 / d_model)

    def forward(self, x, x_kv=None, mask=None):
        # Corrected: each head is computed once only.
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
    Layer normalization per token.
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
    Feed-forward network applied independently to each token.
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
    One BERT-style encoder block:
      1. bidirectional self-attention
      2. residual + layer normalization
      3. feed-forward network
      4. residual + layer normalization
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


print("\nShared utilities loaded.")
print("  softmax, positional_encoding, AttentionHead, MultiHeadAttention")
print("  LayerNorm, FFN, TransformerEncoderBlock")


# %% [2] Full Transformer encoder
class TransformerEncoder:
    """
    Minimal encoder-only Transformer.
    This is the core architectural idea behind BERT/CamemBERT:
      token embeddings + positional encoding + stacked encoder blocks.
    """
    def __init__(self, vocab_size, d_model, num_heads, num_layers, max_len=MAX_LEN):
        self.token_emb = np.random.randn(vocab_size, d_model) * np.sqrt(1.0 / d_model)
        self.pos_enc = positional_encoding(max_len, d_model)
        self.blocks = [
            TransformerEncoderBlock(d_model, num_heads, 4 * d_model)
            for _ in range(num_layers)
        ]

    def forward(self, seq, return_all=False, return_attentions=False):
        if len(seq) == 0:
            raise ValueError("Sequence cannot be empty.")

        x = self.token_emb[seq] + self.pos_enc[:len(seq)]

        all_outputs = [x.copy()]
        all_attentions = []

        for block in self.blocks:
            x, As = block.forward(x)
            all_outputs.append(x.copy())
            all_attentions.append(As)

        if return_all and return_attentions:
            return x, all_outputs, all_attentions
        if return_all:
            return x, all_outputs
        if return_attentions:
            return x, all_attentions
        return x

    def get_sentence_repr(self, seq, method="mean"):
        """
        Pool token representations into one sentence vector.
        """
        x = self.forward(seq)

        if method == "mean":
            return x.mean(axis=0)
        if method == "first":
            return x[0]
        if method == "last":
            return x[-1]

        raise ValueError("method must be 'mean', 'first', or 'last'")


encoder = TransformerEncoder(
    vocab_size=VOCAB_SIZE,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS,
    max_len=MAX_LEN,
)

out = encoder.forward(sequences[0])
print(f"\nEncoder output for one sentence: {out.shape}")
print("Expected shape: (sequence_length, d_model)")


# %% [3] Layer-by-layer representation evolution
_, all_layers = encoder.forward(sequences[0], return_all=True)

layer_names = ["Embedding+PE"] + [f"Block {i+1}" for i in range(NUM_LAYERS)]
tokens = corpus[0].split()

print("\nL2 distance between consecutive layers:")
for i in range(len(all_layers) - 1):
    d = np.linalg.norm(all_layers[i + 1] - all_layers[i], axis=-1).mean()
    print(f"  {layer_names[i]:20s} -> {layer_names[i+1]:10s}: {d:.4f}")

print("\nObservation:")
print("  Residual connections limit abrupt changes.")
print("  Each block refines the representation progressively.")

fig, axes = plt.subplots(1, len(all_layers), figsize=(4.2 * len(all_layers), 5))

if len(all_layers) == 1:
    axes = [axes]

for ax, M, name in zip(axes, all_layers, layer_names):
    sns.heatmap(
        M.T,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        xticklabels=tokens,
        yticklabels=[f"d{i}" for i in range(D_MODEL)] if ax == axes[0] else [],
    )
    ax.set_title(name, fontsize=9)
    ax.set_xticklabels(tokens, rotation=35, ha="right", fontsize=8)

plt.suptitle(f'Layer-by-layer representation evolution — "{corpus[0]}"', fontsize=11)
plt.tight_layout()
plt.savefig("tp1_ch4_layers.png", dpi=120)
plt.show()


# %% [4] Cosine similarity between sentence representations
def cosine_sim(M):
    """
    Cosine similarity measures angular proximity between sentence vectors.
    """
    n = np.linalg.norm(M, axis=1, keepdims=True) + 1e-8
    return (M / n) @ (M / n).T


representations = np.array([
    encoder.get_sentence_repr(s, method="mean")
    for s in sequences
])

sim = cosine_sim(representations)

plt.figure(figsize=(8, 6))
sns.heatmap(
    sim,
    cmap="RdYlGn",
    vmin=-1,
    vmax=1,
    annot=True,
    fmt=".2f",
    xticklabels=[f"S{i+1}" for i in range(len(corpus))],
    yticklabels=[s[:25] + "..." for s in corpus],
)
plt.title(
    "Cosine similarity (random weights — no pre-training)\n"
    "With BERT/CamemBERT these would be semantically meaningful"
)
plt.tight_layout()
plt.savefig("tp1_ch4_sim.png", dpi=120)
plt.show()

print("\nKey insight:")
print("  Without pre-training, similarities are mostly arbitrary.")
print("  BERT works because it was trained on massive text corpora.")


# %% [5] 2D PCA of sentence representations
pca = PCA(n_components=2)
coords = pca.fit_transform(representations)

plt.figure(figsize=(8, 5))
colors = ["steelblue", "tomato", "seagreen", "orange", "purple"]

for i, (x, y) in enumerate(coords):
    plt.scatter(x, y, s=120, color=colors[i % len(colors)], zorder=3)
    plt.annotate(
        f"S{i+1}: {corpus[i][:22]}...",
        (x, y),
        textcoords="offset points",
        xytext=(8, 5),
        fontsize=8,
    )

plt.title("2D PCA of sentence representations\n(random encoder weights)")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
plt.grid(True)
plt.tight_layout()
plt.savefig("tp1_ch4_pca.png", dpi=120)
plt.show()


# %% [6] Classification pipeline: encoder -> pooling -> classifier
scaler = StandardScaler()
X_feat = scaler.fit_transform(representations)

clf = LogisticRegression(random_state=42, max_iter=500)
clf.fit(X_feat, np.array(labels))

preds = clf.predict(X_feat)

print("\nClassification pipeline demonstration:")
print("  encoder -> mean pooling -> logistic regression")
print("  Warning: with random weights and 5 samples, accuracy has no real meaning.\n")

for s, true, pred in zip(corpus, labels, preds):
    ok = "OK" if true == pred else "WRONG"
    print(f'  [{ok}] "{s}" -> true={true}, pred={pred}')


# %% [7] Encoder vs Decoder: bidirectional attention vs causal attention
def create_causal_mask(seq_len):
    """
    Upper-triangular -inf mask for decoder-only models.
    """
    return np.triu(np.ones((seq_len, seq_len)) * (-np.inf), k=1)


fig, axes = plt.subplots(1, 2, figsize=(12, 5))

mask_enc = np.zeros((5, 5))
mask_dec = create_causal_mask(5)

# Corrected: display labels correspond to the mask shown.
display_items = [
    (axes[0], mask_enc, "Encoder (BERT)\nBidirectional — all tokens visible"),
    (axes[1], mask_dec, "Decoder (GPT)\nCausal — future positions masked"),
]

for ax, mask, title in display_items:
    img = np.where(np.isinf(mask), -10, mask)
    ax.imshow(img, cmap="RdBu", vmin=-10, vmax=0)

    for i in range(5):
        for j in range(5):
            v = mask[i, j]
            text = "0" if v == 0 else "-inf"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=11,
                color="black" if v == 0 else "white",
            )

    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels([f"T{j}" for j in range(5)])
    ax.set_yticklabels([f"T{i}" for i in range(5)])
    ax.set_title(title)

plt.tight_layout()
plt.savefig("tp1_ch4_mask.png", dpi=120)
plt.show()

print("\nEncoder vs Decoder:")
print("  Encoder: every token can attend to every other token.")
print("  Decoder: each token can only attend to itself and previous tokens.")


# %% [8] Multi-head attention visualisation
seq_v = sequences[0]
tokens_v = corpus[0].split()

# Visualize attentions from the first encoder block of the actual encoder.
_, all_attentions = encoder.forward(seq_v, return_attentions=True)
As = all_attentions[0]  # first block, list of heads

fig, axes = plt.subplots(1, NUM_HEADS, figsize=(7 * NUM_HEADS, 6))

if NUM_HEADS == 1:
    axes = [axes]

for h, (ax, A_h) in enumerate(zip(axes, As)):
    sns.heatmap(
        A_h,
        ax=ax,
        cmap="Blues",
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".2f",
        xticklabels=tokens_v,
        yticklabels=tokens_v,
    )
    ax.set_title(f"Head {h+1}/{NUM_HEADS}\nA[i,j] = how much token i attends to j")
    ax.set_xlabel("Keys / tokens being read")
    ax.set_ylabel("Queries / current token")

plt.suptitle("Multi-Head Attention — heads may capture different relations", fontsize=11)
plt.tight_layout()
plt.savefig("tp1_ch4_mha.png", dpi=120)
plt.show()

print("\nMulti-head attention:")
print("  Different heads produce different attention patterns.")
print("  In a trained model, heads may specialize in different linguistic relations.")


# %% [9] Reflection questions — answers (full set, aligned with the TP énoncé)
# ----------------------------------------------------------------------
# The TP énoncé "Reflection Questions" section organises 9 questions
# in three groups: Architecture (3), BERT and applications (3),
# Encoder vs Decoder (3). This block answers all of them so that the
# solution file matches the questions of the book one-for-one.
# ----------------------------------------------------------------------
print(
    "\nREFLECTION QUESTIONS — full answers"
    "\n"
    "\n## Architecture"
    "\n"
    "\nQ1. Why stack multiple encoder blocks?"
    "\n   Each block applies one round of self-attention + FFN. Stacking"
    "\n   composes more flexible, hierarchical representations: lower"
    "\n   layers tend to capture local / syntactic relations while higher"
    "\n   layers handle longer-range / semantic ones. Each layer adds a"
    "\n   small refinement; residual connections preserve information."
    "\n   BERT-base = 12 layers, BERT-large = 24."
    "\n"
    "\nQ2. What is the effect of residual connections on the gradient?"
    "\n   Without residuals, gradients have to flow through the full"
    "\n   transformation x -> sublayer(x); in deep networks they vanish"
    "\n   or explode. With residual x + sublayer(x), the identity path"
    "\n   ensures dL/dx = dL/dy * (I + ...), which keeps gradient"
    "\n   magnitude on the same scale and prevents vanishing as depth"
    "\n   grows. Practically, residuals are what make 12+ layer"
    "\n   Transformers trainable."
    "\n"
    "\nQ3. Why does BERT use 12 layers and GPT-3 uses 96?"
    "\n   These are empirical design choices that follow a scaling"
    "\n   pattern: the model is sized to the task and data. BERT was"
    "\n   designed for sentence and paragraph understanding from a"
    "\n   limited-but-clean corpus; 12 layers were sufficient. GPT-3"
    "\n   was designed for open-ended generation across web-scale text;"
    "\n   more layers (and more parameters) capture more world knowledge"
    "\n   and longer-range dependencies. The scaling laws of Kaplan et"
    "\n   al. (2020) showed that larger Transformers benefit reliably"
    "\n   from more depth and width when trained with enough data."
    "\n"
    "\n## BERT and applications"
    "\n"
    "\nQ4. What is Masked Language Modelling (MLM)?"
    "\n   The pre-training objective used by BERT. About 15% of tokens"
    "\n   in the input are randomly hidden (replaced by a [MASK] token),"
    "\n   and the model is trained to predict the original tokens from"
    "\n   their bidirectional context. Unlike GPT's left-to-right next"
    "\n   token prediction, MLM exposes the model to both left and"
    "\n   right context, which is why BERT excels at understanding tasks."
    "\n"
    "\nQ5. Why does BERT use a [CLS] token?"
    "\n   [CLS] is a special token prepended at position 0 of every"
    "\n   input. During pre-training it is trained (via Next Sentence"
    "\n   Prediction) to aggregate sentence-level information through"
    "\n   self-attention. After fine-tuning, the [CLS] vector serves as"
    "\n   a fixed-size summary of the whole sequence, usable as input"
    "\n   to a classification head. It replaces the need for pooling."
    "\n"
    "\nQ6. How does BERT handle sentences of variable lengths?"
    "\n   BERT pads or truncates inputs to a fixed maximum length"
    "\n   (typically 512 tokens) and uses an attention mask to ignore"
    "\n   padding positions. Inside the attention layer, mask entries"
    "\n   add -inf to scores at padded positions so the softmax assigns"
    "\n   them zero weight. Positional encodings are added only for"
    "\n   real (non-padded) positions."
    "\n"
    "\n## Encoder vs Decoder"
    "\n"
    "\nQ7. Why does GPT generate text better than BERT?"
    "\n   GPT is decoder-only with causal (left-to-right) attention,"
    "\n   trained to predict the next token. This objective directly"
    "\n   matches autoregressive generation: at inference time the"
    "\n   model simply samples one token after another. BERT, with"
    "\n   bidirectional attention and MLM pre-training, has no notion"
    "\n   of 'next token' and is awkward to use for generation."
    "\n"
    "\nQ8. Why does BERT understand context better than GPT?"
    "\n   For each token, BERT's bidirectional attention sees both"
    "\n   left AND right context. GPT only sees left context (because"
    "\n   of the causal mask). For tasks like sentiment analysis,"
    "\n   named-entity recognition, or question answering, where the"
    "\n   meaning of a word depends on words coming after it,"
    "\n   bidirectional context is a clear advantage."
    "\n"
    "\nQ9. When should we use encoder-decoder (T5, BART) vs encoder-only"
    "\n    vs decoder-only?"
    "\n   - Encoder-only (BERT, RoBERTa): classification, NER, QA on"
    "\n     short inputs, retrieval embeddings. Best when the output"
    "\n     is a label or a span of the input."
    "\n   - Decoder-only (GPT, LLaMA, Mistral): free-form generation,"
    "\n     chat assistants, code completion, in-context learning."
    "\n     Best when output length is open and the input is a prompt."
    "\n   - Encoder-decoder (T5, BART, mBART): tasks where input and"
    "\n     output are both structured text but differ (translation,"
    "\n     summarisation, paraphrasing). The encoder builds a rich"
    "\n     representation of the source; the decoder generates"
    "\n     conditioned on it via cross-attention."
)

print("\nSpyder note:")
print("  If plots do not appear, run '%matplotlib qt' in the Spyder console and relaunch.")
print("  Expected figures:")
print("    1. layer-by-layer representation heatmaps")
print("    2. cosine similarity heatmap")
print("    3. 2D PCA")
print("    4. encoder vs decoder masks")
print("    5. multi-head attention heatmaps")

