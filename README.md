# Taylor Expansion Predictor: Seq2Seq Mathematical Representation Learning

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)
![SymPy](https://img.shields.io/badge/SymPy-1.12+-green.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

This repository contains a sequence-to-sequence deep learning pipeline for symbolic regression and mathematical representation learning.

**Author:** Mitul Gupta

---

## Overview

The pipeline maps empirical 1D histograms to their underlying symbolic mathematical functions (approximated as 4th-order Taylor expansions around $x=0$), which are verified algebraically using SymPy.

### Note on Mapping & Implementation
* **Scope:** The system is designed to map empirical histogram bin counts to symbolic expressions.
* **Core Engine:** In this implementation, the Seq2Seq models map the **symbolic prefix representations** of functions (e.g. `['sub', 'cos', 'x', 'pow', 'x', 'INT+', '4']` representing $\cos(x) - x^4$) to their corresponding **4th-order Taylor expansion** prefix representations. Data augmentation is applied during training by randomly swapping commutative subtrees (`add` and `mul`).

---

## Evaluation Results

Metrics computed over a held-out test split of 1,000 samples:

| Model Configuration | Exact-Match | Math Equivalence | Δ (Semantic vs. Syntactic) |
| :--- | :---: | :---: | :---: |
| LSTM Baseline (Greedy) | 85.6% | **88.1%** | +2.5% |
| Transformer (Greedy) | 82.4% | **85.8%** | +3.4% |
| Transformer (Beam k=5) | 78.5% | **85.3%** | +6.8% |
| Transformer (Beam k=10) | 75.1% | **82.2%** | +7.1% |
| Transformer (Beam k=20) | 71.8% | **79.3%** | +7.5% |

*The gap between Exact-Match and Math Equivalence increases with beam size because beam search finds alternative but algebraically identical forms (such as commutative variations like `x + 1` vs `1 + x`).*

* **Error Analysis:** 100% of the Transformer's decoding failures were minor coefficient mismatches (mostly due to coefficient rounding). There were 0 structural syntax failures (unparseable equations), showing the model successfully learned the prefix mathematical grammar.

### Performance Visualizations
All evaluation plots can be found in `results/plots/`:

* **Final Results Plot:**
  ![Performance Bar Chart](results/plots/final_results_plot.png)
* **Accuracy vs AST Complexity (Number of nodes):**
  ![Accuracy vs Complexity](results/plots/accuracy_vs_complexity.png)
* **Loss Curves & Transformer Error Taxonomy:**
  ![Loss and Errors](results/plots/training_and_errors.png)

---

## Project Structure

```
taylor-expansion-predictor/
├── data/
│   ├── data_generation.md        # Dataset generation methodology
│   ├── generate.py               # Dataset generation & split utility
│   └── sample_data.json          # Small sample dataset for testing
│
├── notebooks/
│   ├── lstm-training.ipynb       # LSTM training runs
│   ├── transformer-training(1).ipynb # Transformer training runs
│   └── taylor-evaluation.ipynb   # Multi-Beam + SymPy evaluation
│
├── results/
│   ├── comparison.md             # Performance tables & metric comparisons
│   ├── predictions/              # Sample model predictions
│   └── plots/                    # Evaluation graphs & plots
│
└── src/
    ├── models/
    │   ├── base.py               # Base class for Seq2Seq models
    │   ├── lstm.py               # LSTMSeq2Seq implementation with attention
    │   └── transformer.py        # TransformerSeq2Seq with tied embeddings
    ├── dataset.py                # Dataset class & Commutativity Augmentor
    ├── tokenizer.py              # Vocab mapping & SymPy prefix parser
    ├── train.py                  # Training pipeline (AMP + Noam scheduler)
    ├── evaluate.py               # Exact Match & SymPy verification script
    └── utils.py                  # Helper utilities for plotting & checkpoints
```

---

## Getting Started

### 1. Installation
```bash
git clone https://github.com/x3mitul/taylor-expansion-predictor.git
cd taylor-expansion-predictor
pip install -r requirements.txt
```

### 2. Dataset Setup
Download the 1.2M sample dataset (~230MB) and place it in the `data/` directory:
* **Download Link:** [Google Drive](https://drive.google.com/file/d/1fkfF2xIwGr9TGChIfJpV5JXXzXiD2_lv/view?usp=sharing)
* Save as: `data/data_splits.pkl`

If you want to generate a smaller local dataset:
```bash
# Generate 10k samples
python data/generate.py --n_samples 10000 --output taylor_dataset.pkl

# Generate data splits (creates data/data_splits.pkl)
python data/generate.py --split_only --input taylor_dataset.pkl --output data/data_splits.pkl
```

### 3. Model Training
To train the models:
```bash
# Train Transformer with Curriculum Learning and AMP
python src/train.py --model transformer --epochs 25 --use_amp

# Train LSTM Baseline
python src/train.py --model lstm --epochs 30
```

### 4. Running Evaluation
To run the evaluation script:
```bash
# Greedy evaluation
python src/evaluate.py --model_path checkpoints/best_transformer.pt --model transformer --n 1000

# Beam search evaluation
python src/evaluate.py --model_path checkpoints/best_transformer.pt --model transformer --n 1000 --beam_size 5
```

---

## References

1. Guillaume Lample and Francois Charton. *Deep Learning for Symbolic Mathematics*, ICLR 2020.
2. Ashish Vaswani et al. *Attention Is All You Need*, NeurIPS 2017.
3. Aaron Meurer et al. *SymPy: symbolic computing in Python*, PeerJ CS, 2017.
4. Felix Stahlberg. *Neural Machine Translation: A Review*, JAIR, 2020.

---

## License
MIT License. See `LICENSE` for details.
