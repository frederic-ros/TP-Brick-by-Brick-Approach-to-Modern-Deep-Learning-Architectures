#!/usr/bin/env python3
"""
Chapter 5: Decoder / mini-GPT — corrected Spyder version

How to use in Spyder:
  F5           : run the whole script
  Ctrl+Enter   : run the current cell (# %% delimiter)
  Plots appear in the Plots panel or external window depending on Spyder backend.

If plots do not appear:
  In Spyder console, run:
      %matplotlib qt
  then relaunch the script.

Pedagogical goal:
  Build a minimal decoder-only Transformer (mini-GPT) with numpy.
  Understand causal masking, next-token prediction, and autoregressive generation.
"""

# ================================================================
# CONFIGURATION — all parameters here, safe to change
# ================================================================
D_MODEL        = 16
NUM_HEADS      = 2
D_K            = D_MODEL // NUM_HEADS
NUM_BLOCKS     = 1      # decoder blocks, try 2 or 3
N_EPOCHS       = 80     # training epochs
LR             = 0.05   # learning rate
TEMPERATURE    = 0.8    # <1 = sharper, >1 = more random
MAX_NEW_TOKENS = 3      # tokens to generate

# ================================================================
# Imports
# ================================================================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

np.random.seed(42)
plt.style.use("seaborn-v0_8-whitegrid")
plt.ion()  # Helps Spyder display plots interactively


# %% [shared] Utility functions and classes
# ----------------------------------------------------------------
# These classes are shared across the Transformer TPs.
# The >> WHY comments explain the design choices.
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

        # Mask is usually 0 for allowed positions and -inf for forbidden positions.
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


print("Shared utilities loaded.")
print("  softmax, positional_encoding, AttentionHead, MultiHeadAttention")
print("  LayerNorm, FFN")


# %% [step1] Encoder vs Decoder — conceptual comparison
print("\nENCODER vs DECODER — fundamental differences:")
print()
print(f"{'':4} {'ENCODER (BERT)':30} {'DECODER (GPT)':30}")
print("-" * 68)
print(f"{'Attn':4} {'Bidirectional full matrix':30} {'Causal triangular mask':30}")
print(f"{'Goal':4} {'Understand complete sequence':30} {'Generate token by token':30}")
print(f"{'Mask':4} {'None':30} {'Upper-triangular -inf':30}")
print(f"{'Eg.':4} {'BERT, RoBERTa, CamemBERT':30} {'GPT-2, GPT-4, LLaMA':30}")
print(f"{'Task':4} {'Classification, NER, QA':30} {'Generation, chat, code':30}")
print()
print("WHY the causal constraint in the decoder?")
print("  During generation, future tokens do not exist yet.")
print("  The model must predict token t+1 using ONLY tokens 0..t.")
print("  The mask enforces this at training time: no cheating.")


# %% [1] Corpus
corpus = [
    "[START] le chat mange",
    "[START] le chien mange",
    "[START] le chat aime",
    "[START] le chien aime",
]

vocab = sorted(set(w for s in corpus for w in s.split()))
word_to_idx = {w: i for i, w in enumerate(vocab)}
idx_to_word = {i: w for w, i in word_to_idx.items()}

VOCAB_SIZE = len(vocab)
sequences = [[word_to_idx[w] for w in s.split()] for s in corpus]

print("\nVocabulary:", vocab)
print("Sequences:", sequences)


# %% [2] Causal mask
def create_causal_mask(n):
    """
    Upper triangular mask:
      - 0 for allowed positions
      - -inf for future positions
    """
    return np.triu(np.ones((n, n)) * (-np.inf), k=1)


m = create_causal_mask(4)
print("\nCausal mask (4x4):")
print(m)

fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(np.where(np.isinf(m), -1, 0), cmap="RdYlGn", vmin=-1, vmax=0)

for i in range(4):
    for j in range(4):
        v = m[i, j]
        ax.text(
            j, i,
            "0" if v == 0 else "-inf",
            ha="center",
            va="center",
            fontsize=12,
            color="black" if v == 0 else "red",
            fontweight="bold",
        )

ax.set_xticks(range(4))
ax.set_yticks(range(4))
ax.set_xticklabels([f"K{j}" for j in range(4)])
ax.set_yticklabels([f"Q{i}" for i in range(4)])
ax.set_title("Causal mask: token i sees only tokens <= i")
plt.tight_layout()
plt.show()


# %% [3] Decoder block
class TransformerDecoderBlock:
    """
    Minimal decoder block:
      1. masked self-attention
      2. residual + layer norm
      3. feed-forward network
      4. residual + layer norm
    """
    def __init__(self, d_model, num_heads):
        self.masked_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FFN(d_model)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)

    def forward(self, x, return_attention=False):
        T = x.shape[0]
        mask = create_causal_mask(T)

        z, As = self.masked_attn.forward(x, mask=mask)
        x1 = self.norm1.forward(x + z)
        x2 = self.norm2.forward(x1 + self.ffn.forward(x1))

        if return_attention:
            return x2, As

        return x2


blk = TransformerDecoderBlock(D_MODEL, NUM_HEADS)
Xin = np.random.randn(4, D_MODEL) * 0.1
out = blk.forward(Xin)
print(f"\nDecoder block test: Input {Xin.shape} -> Output {out.shape}  OK")


# %% [4] MiniGPT model and training data
X_train = [seq[:-1] for seq in sequences]
Y_train = [seq[1:] for seq in sequences]


class MiniGPT:
    """
    Minimal decoder-only Transformer:
      token embedding + positional encoding
      N masked decoder blocks
      output projection to vocabulary logits
    """
    def __init__(self, vocab_size, d_model, num_heads, num_blocks=NUM_BLOCKS):
        self.token_emb = np.random.randn(vocab_size, d_model) * 0.1
        self.PE = positional_encoding(20, d_model)
        self.blocks = [
            TransformerDecoderBlock(d_model, num_heads)
            for _ in range(num_blocks)
        ]
        self.W_out = np.random.randn(d_model, vocab_size) * np.sqrt(1.0 / d_model)
        self.b_out = np.zeros(vocab_size)

    def logits(self, seq):
        if len(seq) == 0:
            raise ValueError("Sequence cannot be empty.")

        x = self.token_emb[seq] + self.PE[:len(seq)]

        for b in self.blocks:
            x = b.forward(x)

        return x @ self.W_out + self.b_out

    def forward(self, seq):
        return softmax(self.logits(seq))


def cross_entropy(probs, targets):
    """
    Mean next-token cross entropy.
    """
    if len(targets) == 0:
        return 0.0

    return -np.mean([
        np.log(probs[t, targets[t]] + 1e-9)
        for t in range(len(targets))
    ])


def train_gpt(model, X_seqs, Y_seqs, n_epochs=N_EPOCHS, lr=LR):
    """
    Very simple numerical-gradient training.
    Pedagogical but slow. We only train W_out and b_out.
    """
    losses = []
    eps = 1e-5

    for epoch in range(n_epochs):
        epoch_loss = 0.0

        for X, Y in zip(X_seqs, Y_seqs):
            probs = model.forward(X)
            epoch_loss += cross_entropy(probs, Y)

            # Numerical gradient only on output layer.
            for param in [model.W_out, model.b_out]:
                grad = np.zeros_like(param)
                it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])

                while not it.finished:
                    ix = it.multi_index
                    orig = param[ix]

                    param[ix] = orig + eps
                    lp = cross_entropy(model.forward(X), Y)

                    param[ix] = orig - eps
                    lm = cross_entropy(model.forward(X), Y)

                    grad[ix] = (lp - lm) / (2 * eps)
                    param[ix] = orig

                    it.iternext()

                param -= lr * grad

        avg = epoch_loss / len(X_seqs)
        losses.append(avg)

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch + 1}/{n_epochs}  Loss: {avg:.4f}")

    return losses


gpt = MiniGPT(VOCAB_SIZE, D_MODEL, NUM_HEADS, NUM_BLOCKS)
print(f"\nTraining: {N_EPOCHS} epochs, lr={LR}, {NUM_BLOCKS} block(s)")

losses = train_gpt(gpt, X_train, Y_train)

plt.figure(figsize=(8, 4))
plt.plot(losses, "g-")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title(f"Mini-GPT training (lr={LR})")
plt.grid(True)
plt.tight_layout()
plt.show()


# %% [5] Visualize masked self-attention after training
example_seq = sequences[0][:-1]  # [START] le chat
example_tokens = [idx_to_word[i] for i in example_seq]

x = gpt.token_emb[example_seq] + gpt.PE[:len(example_seq)]
_, attns = gpt.blocks[0].forward(x, return_attention=True)

# Show first attention head
A0 = attns[0]

plt.figure(figsize=(6, 5))
sns.heatmap(
    A0,
    cmap="YlOrRd",
    vmin=0,
    vmax=1,
    annot=True,
    fmt=".2f",
    xticklabels=example_tokens,
    yticklabels=example_tokens,
)
plt.title("Masked self-attention in Mini-GPT\nEach token can only attend to itself and previous tokens")
plt.xlabel("Keys / previous context")
plt.ylabel("Queries / current token")
plt.tight_layout()
plt.show()


# %% [6] Autoregressive generation
def sample_from_logits(logits, temperature=1.0):
    """
    Temperature should be applied to logits, not already-normalized probabilities.
    """
    temperature = max(temperature, 1e-6)
    probs = softmax(logits / temperature)
    return np.random.choice(len(probs), p=probs)


def generate(model, start, max_new=MAX_NEW_TOKENS, temperature=TEMPERATURE):
    """
    Autoregressive generation:
      repeatedly predict next token from all previous tokens.
    """
    generated = list(start)

    for _ in range(max_new):
        logits = model.logits(generated)[-1]
        next_token = sample_from_logits(logits, temperature=temperature)
        generated.append(int(next_token))

    return generated


start = [word_to_idx["[START]"]]
gen_seqs = []

for trial in range(20):
    np.random.seed(trial)
    gen = generate(gpt, start)
    gen_seqs.append(" ".join(idx_to_word.get(i, f"?{i}") for i in gen))

print(f"\nGenerated sequences (temperature={TEMPERATURE}):")
for seq, count in Counter(gen_seqs).most_common(8):
    print(f"  {count}x  '{seq}'")


# %% [7] Temperature comparison
temps = [0.4, 0.8, 1.5]
all_counts = {}

for temp in temps:
    generated = []
    for trial in range(50):
        np.random.seed(trial)
        gen = generate(gpt, start, temperature=temp)
        generated.append(" ".join(idx_to_word.get(i, f"?{i}") for i in gen))
    all_counts[temp] = Counter(generated).most_common(5)

print("\nTemperature comparison:")
for temp, counts in all_counts.items():
    print(f"\nTemperature={temp}")
    for seq, count in counts:
        print(f"  {count}x  '{seq}'")


# %% [7b] Stacking experiment: 1, 2, 4 decoder blocks
# ----------------------------------------------------------------------
# The TP énoncé Step 8 asks to experiment with stacking multiple
# decoder blocks (try with 1, 2, 4 blocks) and compare their
# convergence and generation quality. This block does that.
#
# Note: numerical-gradient training is intentionally slow, so for the
# stacking comparison we use a reduced number of epochs to keep the
# total runtime reasonable. The pedagogical point — deeper = slower
# convergence-per-epoch but typically lower final loss — is visible.
# ----------------------------------------------------------------------
N_EPOCHS_STACK = max(15, N_EPOCHS // 4)
LR_STACK = LR

results_by_depth = {}

for n_blocks_test in [1, 2, 4]:
    print(f"\nTraining a mini-GPT with {n_blocks_test} decoder block(s)...")
    np.random.seed(123)  # same seed for fair comparison
    gpt_test = MiniGPT(VOCAB_SIZE, D_MODEL, NUM_HEADS, num_blocks=n_blocks_test)
    loss_curve = train_gpt(
        gpt_test, X_train, Y_train,
        n_epochs=N_EPOCHS_STACK, lr=LR_STACK,
    )
    results_by_depth[n_blocks_test] = (gpt_test, loss_curve)
    print(f"  final loss with {n_blocks_test} block(s): {loss_curve[-1]:.4f}")


# Loss curves on a single plot
plt.figure(figsize=(9, 4))
colors = {1: "tab:blue", 2: "tab:orange", 4: "tab:red"}
for n_blocks_test, (_, loss_curve) in results_by_depth.items():
    plt.plot(loss_curve, label=f"{n_blocks_test} block(s)",
             color=colors[n_blocks_test], marker="o", markersize=3)

plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.title(f"Stacking effect: {N_EPOCHS_STACK} epochs, lr={LR_STACK}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# Qualitative generation comparison from a fixed prompt
prompt_seq = sequences[0][:2]  # "[START] le"
print(
    f"\nGeneration comparison from prompt = "
    f"{[idx_to_word[i] for i in prompt_seq]}"
)
for n_blocks_test, (gpt_test, _) in results_by_depth.items():
    gen = generate(gpt_test, prompt_seq, max_new=MAX_NEW_TOKENS, temperature=0.8)
    words = [idx_to_word[i] for i in gen]
    print(f"  {n_blocks_test} block(s): {' '.join(words)}")

print(
    "\nObservations:\n"
    "  - Deeper models (more blocks) typically reach a lower training loss\n"
    "    but each epoch is proportionally slower.\n"
    "  - On a tiny corpus, depth quickly overfits: more is not always better.\n"
    "  - GPT-2 uses 12 blocks; GPT-3 uses 96; GPT-4-class models use much more.\n"
    "    The same architecture scales — what changes is depth, width, and data."
)


# %% [synthesis] Final summary
print(
    "\nWHAT YOU BUILT:\n"
    "  Causal mask: -inf above diagonal -> future tokens contribute 0\n"
    "  DecoderBlock: masked self-attention + FFN + residual + LayerNorm\n"
    "  MiniGPT: embedding + positional encoding -> decoder blocks -> logits -> softmax\n"
    "  Training: next-token prediction, the language modeling objective\n"
    "  Generation: autoregressive, append one token at a time\n"
    "  Temperature: controls diversity during sampling\n"
    "\n"
    f"Our mini-GPT: {NUM_BLOCKS} block(s) | GPT-2: 12 | GPT-3: 96 | GPT-4-class models: much larger\n"
)

print("\nSpyder note:")
print("  If plots do not appear, run '%matplotlib qt' in the Spyder console and relaunch.")
print("  Expected figures:")
print("    1. causal mask")
print("    2. training loss")
print("    3. masked self-attention heatmap")
