#!/usr/bin/env python3
"""
TP2 — Chapter 2: Guided Multi-Head Attention — corrected Spyder version

How to use in Spyder:
  F5           : run the whole script
  Ctrl+Enter   : run the current cell (# %% delimiter)
  Plots appear in the Plots panel or external window depending on Spyder backend.

If plots do not appear:
  In Spyder console, run:
      %matplotlib qt
  then relaunch the script.

Pedagogical goal:
  Understand why multi-head attention is useful:
    - several heads can look at different relationships
    - attention makes token representations context-dependent
    - the same word can have different representations in different contexts

Important note:
  This is a pedagogical numpy implementation.
  We train only the output layer for simplicity.
  The attention weights are mostly random, but the visualizations show the mechanism.
"""

# ================================================================
# CONFIGURATION
# ================================================================
D_MODEL   = 8
NUM_HEADS = 2
D_K       = D_MODEL // NUM_HEADS
N_EPOCHS  = 80
LR        = 0.05

# ================================================================
# Imports
# ================================================================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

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


print("Shared utilities loaded.")
print("  softmax, positional_encoding, AttentionHead, MultiHeadAttention")
print("  LayerNorm, FFN")


# %% [1] Corpus
corpus = [
    "I like cats",
    "You like dogs",
    "Cats eat fish",
    "Dogs chase cats",
    "I eat fish",
]

# Use lowercase vocabulary so "Cats" and "cats" are the same token.
def tokenize(sentence):
    return sentence.lower().split()

vocab = sorted(set(w for s in corpus for w in tokenize(s)))
word_to_idx = {w: i for i, w in enumerate(vocab)}
idx_to_word = {i: w for w, i in word_to_idx.items()}

VOCAB_SIZE = len(vocab)
sequences = [[word_to_idx[w] for w in tokenize(s)] for s in corpus]

print("\nVocabulary:", vocab)
for s, seq in zip(corpus, sequences):
    print(f'  "{s}" -> {seq}')


# %% [2] Initial embeddings: context-free
token_emb_demo = np.random.randn(VOCAB_SIZE, D_MODEL) * 0.1

print("\nContext-free embedding demonstration")
print("'cats' before attention:", token_emb_demo[word_to_idx["cats"]].round(3))
print("Same word = same vector everywhere before attention.")
print("Attention will make the representation depend on neighboring words.")


# %% [3] Sequence next-token task
def build_sequence_data(seqs):
    """
    Build training examples for next-token prediction.

    Input:
      X = sequence without last token
      Y = next-token targets, i.e. sequence without first token

    Example:
      "i like cats"
      X = ["i", "like"]
      Y = ["like", "cats"]
    """
    X, Y = [], []

    for seq in seqs:
        if len(seq) >= 2:
            X.append(seq[:-1])
            Y.append(seq[1:])

    return X, Y


X_data, Y_data = build_sequence_data(sequences)

print("\nTraining examples:")
for X, Y in zip(X_data, Y_data):
    print(
        "  X:",
        [idx_to_word[i] for i in X],
        " -> Y:",
        [idx_to_word[i] for i in Y],
    )


# %% [4] Model + training
class SimpleTransformer:
    """
    Minimal sequence model:
      token embeddings + positional encoding
      multi-head self-attention
      output projection to vocabulary

    For simplicity, we train only W_out and b_out.
    Attention weights remain mostly random.
    This keeps the code readable while showing the full forward mechanism.
    """
    def __init__(self, vocab_size, d_model, num_heads):
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.token_emb = np.random.randn(vocab_size, d_model) * 0.1
        self.PE = positional_encoding(20, d_model)
        self.W_out = np.random.randn(d_model, vocab_size) * np.sqrt(1.0 / d_model)
        self.b_out = np.zeros(vocab_size)

    def encode(self, seq):
        x = self.token_emb[seq] + self.PE[:len(seq)]
        z, As = self.mha.forward(x)
        return z, As

    def logits(self, seq):
        z, _ = self.encode(seq)
        return z @ self.W_out + self.b_out

    def forward(self, seq):
        return softmax(self.logits(seq))


def cross_entropy_sequence(probs, targets):
    """
    Mean cross entropy over sequence positions.
    """
    return -np.mean([
        np.log(probs[t, targets[t]] + 1e-9)
        for t in range(len(targets))
    ])


model = SimpleTransformer(VOCAB_SIZE, D_MODEL, NUM_HEADS)

losses = []

for epoch in range(N_EPOCHS):
    epoch_loss = 0.0

    for X, Y in zip(X_data, Y_data):
        probs = model.forward(X)
        epoch_loss += cross_entropy_sequence(probs, Y)

        # Gradient for output layer only.
        # This is standard softmax CE gradient: probs - onehot(target).
        z, _ = model.encode(X)
        dlogits = probs.copy()

        for t, target in enumerate(Y):
            dlogits[t, target] -= 1.0

        dlogits /= len(Y)

        grad_W = z.T @ dlogits
        grad_b = dlogits.sum(axis=0)

        model.W_out -= LR * grad_W
        model.b_out -= LR * grad_b

    avg = epoch_loss / len(X_data)
    losses.append(avg)

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch + 1}/{N_EPOCHS}  Loss: {avg:.4f}")

plt.figure(figsize=(8, 4))
plt.plot(losses, "b-")
plt.axhline(np.log(VOCAB_SIZE), color="r", linestyle="--", label="Random baseline")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title(f"Training output layer only (lr={LR})")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# %% [5] Attention visualization
fig, axes = plt.subplots(
    NUM_HEADS,
    len(sequences),
    figsize=(4.5 * len(sequences), 4.5 * NUM_HEADS),
    squeeze=False,
)

for j, (seq, phrase) in enumerate(zip(sequences, corpus)):
    words = tokenize(phrase)
    X_seq = model.token_emb[seq] + model.PE[:len(seq)]
    _, As = model.mha.forward(X_seq)

    for h, A_h in enumerate(As):
        ax = axes[h, j]
        sns.heatmap(
            A_h,
            ax=ax,
            cmap="Blues",
            vmin=0,
            vmax=1,
            annot=True,
            fmt=".2f",
            xticklabels=words,
            yticklabels=words,
        )
        ax.set_title(f"Head {h + 1} — '{phrase}'", fontsize=8)

plt.suptitle("Multi-head self-attention patterns")
plt.tight_layout()
plt.show()


# %% [6] Contextualized embeddings
def get_contextual_vector(seq, pos):
    """
    Return contextualized vector for token at position pos.
    """
    Z, _ = model.encode(seq)
    return Z[pos]


# "cats" appears in several contexts:
#   "i like cats"      -> object at position 2
#   "cats eat fish"    -> subject at position 0
#   "dogs chase cats"  -> object at position 2
cats_like = get_contextual_vector(sequences[0], 2)
cats_subject = get_contextual_vector(sequences[2], 0)
cats_chased = get_contextual_vector(sequences[3], 2)

print("\nContextualized representation of the same token 'cats':")
print("'cats' in 'I like cats'     :", cats_like.round(3))
print("'cats' in 'Cats eat fish'   :", cats_subject.round(3))
print("'cats' in 'Dogs chase cats' :", cats_chased.round(3))

print("\nL2 distances:")
print(f"  like vs subject : {np.linalg.norm(cats_like - cats_subject):.4f}")
print(f"  like vs chased  : {np.linalg.norm(cats_like - cats_chased):.4f}")
print(f"  subject vs chased: {np.linalg.norm(cats_subject - cats_chased):.4f}")

print("\nKey idea:")
print("  Before attention: 'cats' has one fixed embedding.")
print("  After attention: its vector changes depending on context.")


# %% [7] PCA visualization of contextualized token vectors
context_vectors = []
labels = []

for sent_id, (phrase, seq) in enumerate(zip(corpus, sequences)):
    Z, _ = model.encode(seq)
    words = tokenize(phrase)

    for pos, word in enumerate(words):
        context_vectors.append(Z[pos])
        labels.append(f"{word}\nS{sent_id + 1}")

context_vectors = np.array(context_vectors)

pca = PCA(n_components=2)
coords = pca.fit_transform(context_vectors)

plt.figure(figsize=(9, 6))
for (x, y), label in zip(coords, labels):
    plt.scatter(x, y, s=80)
    plt.annotate(label, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)

plt.title("PCA of contextualized token vectors")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
plt.grid(True)
plt.tight_layout()
plt.show()


# %% [8] Small qualitative next-token check
print("\nNext-token predictions:")

for phrase, seq in zip(corpus, sequences):
    X = seq[:-1]
    Y = seq[1:]
    probs = model.forward(X)

    print(f"\nInput prefix from: '{phrase}'")
    for t in range(len(X)):
        top = np.argsort(probs[t])[::-1][:3]
        print(
            f"  after '{idx_to_word[X[t]]}' "
            f"target='{idx_to_word[Y[t]]}' | top3:",
            [(idx_to_word[i], round(float(probs[t, i]), 3)) for i in top],
        )


# %% [8b] Comparison: 1 head vs 2 heads
# ----------------------------------------------------------------------
# The TP énoncé Step 4 asks to "Compare contextualised embeddings
# (1 head vs 2 heads)" and to "measure prediction performance".
# This block trains two fresh models with NUM_HEADS = 1 and NUM_HEADS = 2
# on the same corpus, then compares their final loss and the spread of
# their contextualised representations.
# ----------------------------------------------------------------------

def train_model_heads(num_heads, n_epochs=N_EPOCHS, lr=LR, seed=0):
    """Train a fresh SimpleTransformer with `num_heads` heads.

    Returns the trained model and the loss history.
    """
    rng_state = np.random.get_state()
    np.random.seed(seed)
    m = SimpleTransformer(VOCAB_SIZE, D_MODEL, num_heads)
    np.random.set_state(rng_state)

    loss_hist = []
    for _epoch in range(n_epochs):
        epoch_loss = 0.0
        for Xi, Yi in zip(X_data, Y_data):
            probs = m.forward(Xi)
            epoch_loss += cross_entropy_sequence(probs, Yi)
            z, _ = m.encode(Xi)
            dlogits = probs.copy()
            for t, target in enumerate(Yi):
                dlogits[t, target] -= 1.0
            dlogits /= len(Yi)
            m.W_out -= lr * (z.T @ dlogits)
            m.b_out -= lr * dlogits.sum(axis=0)
        loss_hist.append(epoch_loss / len(X_data))
    return m, loss_hist


print("\nTraining model with 1 head...")
model_h1, losses_h1 = train_model_heads(num_heads=1, seed=42)
print(f"  1-head final loss: {losses_h1[-1]:.4f}")

print("\nTraining model with 2 heads...")
model_h2, losses_h2 = train_model_heads(num_heads=2, seed=42)
print(f"  2-head final loss: {losses_h2[-1]:.4f}")

# Compare contextualised representation spread for the token 'cats'
# in its different contexts (sentences 0, 2, 3 contain 'cats').
def cats_contexts_spread(m):
    """L2 distance between contextualised 'cats' vectors across sentences."""
    cats_idx = vocab.index("cats")
    vectors = []
    for seq in sequences:
        if cats_idx in seq:
            X = m.token_emb[seq] + m.PE[:len(seq)]
            z, _ = m.mha.forward(X)
            pos = seq.index(cats_idx)
            vectors.append(z[pos])
    if len(vectors) < 2:
        return 0.0
    arr = np.array(vectors)
    diffs = [
        np.linalg.norm(arr[i] - arr[j])
        for i in range(len(arr)) for j in range(i + 1, len(arr))
    ]
    return float(np.mean(diffs))


spread_h1 = cats_contexts_spread(model_h1)
spread_h2 = cats_contexts_spread(model_h2)

print(
    "\nContextualisation strength (mean pairwise L2 between "
    "contextualised 'cats' vectors):"
    f"\n  1 head : {spread_h1:.4f}"
    f"\n  2 heads: {spread_h2:.4f}"
)
print(
    "Larger spread = more context-dependent representation.\n"
    "On a 5-sentence corpus the effect is modest, but multiple heads\n"
    "typically yield richer (more spread-out) contextualisations."
)

# Visual comparison: loss curves
plt.figure(figsize=(9, 4))
plt.plot(losses_h1, "b-o", markersize=3, label="1 head")
plt.plot(losses_h2, "r-s", markersize=3, label="2 heads")
plt.axhline(np.log(VOCAB_SIZE), color="gray", linestyle="--",
            label="Random baseline")
plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.title("Training loss: 1 head vs 2 heads (same seed)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# %% [synthesis] Final summary
print(
    "\nWHAT YOU BUILT AND TESTED:\n"
    "  1. A minimal multi-head attention module.\n"
    "  2. A small sequence next-token prediction model.\n"
    "  3. Attention heatmaps for several sentences and heads.\n"
    "  4. Contextualized embeddings: same word, different context, different vector.\n"
    "  5. PCA visualization of contextualized token representations.\n"
    "\n"
    "Main takeaway:\n"
    "  Multi-head attention lets tokens exchange information.\n"
    "  After attention, a word is no longer just a dictionary vector:\n"
    "  it becomes a context-dependent representation.\n"
)

print("Expected figures:")
print("  1. training loss")
print("  2. multi-head attention heatmaps")
print("  3. PCA of contextualized token vectors")

print("\nSpyder note:")
print("  If plots do not appear, run '%matplotlib qt' in the Spyder console and relaunch.")
