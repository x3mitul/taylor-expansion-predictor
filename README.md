# FASEROH: Fast Accurate Symbolic Empirical Representation Of Histograms

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)
![SymPy](https://img.shields.io/badge/SymPy-1.12+-green.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

> GSoC 2026 — ML4SCI Proposal Test Task Implementation
> **Author:** Mitul Gupta | **Mentors:** Abdulhakim Alnuqaydan, Harrison Prosper

---

## Overview

FASEROH is a sequence-to-sequence (Seq2Seq) Deep Learning pipeline that learns to map empirical 1D histogram bin counts directly to their **symbolic mathematical function** (4th-order Taylor expansions), verified algebraically using SymPy.

---

## Key Results

| Model                   | Exact-Match | Math Equiv. |
| ----------------------- | ----------- | ----------- |
| LSTM Baseline (Greedy)  | 85.6%       | **88.1%**   |
| Transformer (Greedy)    | 82.4%       | **85.8%**   |
| Transformer (Beam k=5)  | 78.5%       | **85.3%**   |
| Transformer (Beam k=10) | 75.1%       | **82.2%**   |

> 100% of Transformer failures were minor coefficient errors - zero structural syntax failures observed.

---

## Project Structure

```
taylor-expansion-predictor/
├── data/
│   ├── data_generation.md        # Dataset generation methodology
│   ├── generate.py               # Data generation script
│   └── sample_data.json          # Small sample for quick testing
│
├── notebooks/
│   ├── lstm-training.ipynb       # Notebook 1: LSTM Baseline
│   ├── taylor-evaluation.ipynb   # Notebook 3: Multi-Beam + SymPy eval
│   └── transformer-training(1).ipynb # Notebook 2: Transformer training
│
├── report/
│   └── README.md                 # Project report details
│
├── results/
│   ├── comparison.md             # Full metrics table
│   ├── plots/                    # High-resolution evaluation graphs
│   │   └── README.md
│   └── predictions/              # Sample model predictions
│       └── sample_predictions.md
│
├── src/
│   ├── __init__.py
│   ├── dataset.py                # Tokenizer, curriculum sampler
│   ├── evaluate.py               # SymPy math equivalence + error taxonomy
│   ├── tokenizer.py              # Prefix token vocabulary
│   ├── train.py                  # AMP + gradient accumulation loop
│   ├── utils.py                  # Helpers, checkpointing, plotting
│   └── models/
│       ├── __init__.py
│       ├── base.py               # Base model class
│       ├── lstm.py               # LSTMSeq2Seq baseline
│       └── transformer.py        # TransformerSeq2Seq architecture
│
├── requirements.txt
└── README.md
```

---

## Dataset

1.2 million synthetically generated (histogram, Taylor expansion) pairs via recursive SymPy AST pipeline.

**Generation steps:**

1. Randomly compose base physics functions using {+, \*, /, sin, cos, exp, ...}
2. Compute 4th-order Taylor expansion around x=0
3. Integrate over [0,1], normalize to valid probability density
4. Simulate Poisson-distributed bin counts as histogram input

> Full dataset (~230MB) hosted on Google Drive: [\https://drive.google.com/file/d/1fkfF2xIwGr9TGChIfJpV5JXXzXiD2_lv/view?usp=sharing]

Place the downloaded file at data/data_splits.pkl.

---

## Challenges Overcome

- **Data Generation (12+ hours):** Generating and validity-filtering 1.2M SymPy samples required careful parallelization strategies.
- **Kaggle GPU Limits:** Training a 15M-parameter Transformer under a 12-hour session quota required AMP (mixed-precision) + async checkpointing.
- **Mathematical Evaluation:** SymPy equivalence checking was integrated directly into the Multi-Beam inference loop to correctly measure true model accuracy.

---

## Quickstart

```bash
git clone https://github.com/x3mitul/taylor-expansion-predictor
cd taylor-expansion-predictor
pip install -r requirements.txt

# Train Transformer
python src/train.py --model transformer --epochs 25 --use_amp

# Evaluate with SymPy equivalence
python src/evaluate.py --model_path checkpoints/best_transformer.pt --beam_size 5
```

---

## References

1. Guillaume Lample and Francois Charton. _Deep Learning for Symbolic Mathematics_, ICLR 2020.
2. Ashish Vaswani et al. _Attention Is All You Need_, NeurIPS 2017.
3. Aaron Meurer et al. _SymPy: symbolic computing in Python_, PeerJ CS, 2017.
4. Felix Stahlberg. _Neural Machine Translation: A Review_, JAIR, 2020.

---

## License

MIT License
