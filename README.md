# Practical Labs — Understanding Transformers

Companion code for the book *Understanding Transformers: From Intuition to Practice*.
Each lab corresponds to a chapter of the book and is provided in two formats:

* **Jupyter notebook** (`*.ipynb`) — open in JupyterLab, VS Code, or Google Colab.
* **Spyder script** (`*.py`) — open in Spyder; cells are delimited by `# %%`.

Both formats produce the same results.

## Contents

| Chapter | Topic | Notebook | Script |
|---|---|---|---|
| 2 | Self-attention (basics) | `TP1_Chapter2_Solution.ipynb` | `chapter2_tp1_self_attention_spyder.py` |
| 2 | Multi-head attention | `TP2_Chapter2_Solution.ipynb` | `chapter2_tp2_multihead_attention_spyder.py` |
| 3 | Positional encoding, FFN, LayerNorm | `TP1_Chapter3_Solution.ipynb` | `chapter3_tp1_positional_ffn_layernorm_spyder.py` |
| 3 | Encoder block ablation | `TP2_Chapter3_Solution.ipynb` | `chapter3_tp2_encoder_ablation_spyder.py` |
| 4 | Transformer encoder | `TP1_Chapter4_Solution.ipynb` | `chapter4_encoder_spyder.py` |
| 5 | Decoder / mini-GPT | `TP_Chapter5_Solution.ipynb` | `chapter5_minigpt_spyder.py` |
| 6 | Full Transformer | `TP_Chapter6_Solution.ipynb` | `chapter6_transformer_spyder.py` |

## Installation

The code uses NumPy throughout, with optional autograd (PyTorch or TensorFlow) for
faster training in selected exercises.

```bash
pip install -r requirements.txt
```

## Pedagogical principles

These labs are written to be **transparent rather than fast**:

* All forward passes are implemented from scratch in NumPy.
* Where applicable, gradients are computed by finite differences so that every
  parameter update is visible step by step.
* Convergence is partial by design: the goal is to make the mechanism legible,
  not to reach state-of-the-art metrics.
* For each lab, an optional autograd version (PyTorch or Keras) is provided
  in a commented block at the end of the script. Uncomment it after installing
  the corresponding framework.

## Reproducibility

All scripts call `np.random.seed(42)`. Running the same script twice produces
identical numbers and figures.

## Running

* **Jupyter:** open the notebook and run all cells, or use *Restart & Run All*.
* **Spyder:** open the script, press F5 to run everything, or `Ctrl+Enter` to
  run the current cell. If figures do not appear, run `%matplotlib qt` in the
  console once and re-launch.
* **Headless / CI:** the scripts work without a display backend if you set
  `matplotlib.use("Agg")` before importing `pyplot`.

## Tested with

* Python 3.10+
* NumPy 1.26 / 2.x
* matplotlib 3.7+
* seaborn 0.13+
* scikit-learn 1.3+
* PyTorch 2.0+ (optional)

## License

This material accompanies the book *Understanding Transformers: From Intuition to
Practice* (Springer Nature). The code is provided for educational use.
