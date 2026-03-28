# Dataset Generation Pipeline

## Overview

The FASEROH training dataset consists of **1.2 million** (histogram, Taylor expansion) pairs,
generated entirely from scratch using a custom recursive SymPy AST pipeline.

> ⚠️ The full dataset (~230MB) is hosted externally due to GitHub file size limits.
> **Download:** [Google Drive](https://drive.google.com/file/d/1fkfF2xIwGr9TGChIfJpV5JXXzXiD2_lv/view?usp=sharing)  
> Place the file at `data/data_splits.pkl` before running any training scripts.

---

## Generation Algorithm

### Step 1 — Random Function Composition

A random mathematical expression is built by recursively combining base functions
using a Probabilistic Context-Free Grammar (PCFG):

**Leaf nodes (terminals):**
- Variable: `x`
- Integer constants: randomly sampled from `[-5, 5]`

**Unary operators:**
`sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `sinh`, `cosh`, `tanh`

**Binary operators:**
`add (+)`, `sub (-)`, `mul (*)`, `div (/)`, `pow (**)`

Complexity is controlled by setting a maximum AST depth (2–8 levels),
producing expressions from 2 to 17+ nodes.

### Step 2 — Taylor Expansion via SymPy

Each expression `f(x)` is expanded to 4th order around `x = 0`:

```python
import sympy as sp
x = sp.Symbol('x')
taylor = sp.series(f, x, 0, n=5).removeO()
```

### Step 3 — Normalization & Validity Filtering

The resulting polynomial is filtered for validity:
- **Integrable:** `∫₀¹ f(x) dx` must be finite and non-zero
- **Non-trivial:** Output must contain at least one non-zero coefficient
- **Bounded:** All Taylor coefficients must fall within `[-1000, 1000]`

Invalid samples (e.g., `log(0)`, `1/0`, imaginary outputs) are discarded (~18% rejection rate).

### Step 4 — Histogram Simulation

The normalized PDF is used to simulate 30-bin Poisson histogram bin counts:

```python
import numpy as np
bins = np.linspace(0, 1, 31)        # 30 bins on [0, 1]
bin_centers = (bins[:-1] + bins[1:]) / 2
true_probs  = f_normalized(bin_centers)
counts      = np.random.poisson(lam=true_probs * N_EVENTS)  # N_EVENTS ~ 1000
```

### Step 5 — Prefix Tokenization

Both the histogram input and Taylor expansion output are converted to
**prefix-notation token sequences**:

| Expression      | Prefix Token Sequence                  |
|-----------------|----------------------------------------|
| `x + 1`         | `add x INT+ 1`                         |
| `sin(x) * x²`   | `mul sin x pow x INT+ 2`               |
| `3x³ - x/2`     | `sub mul INT+ 3 pow x INT+ 3 div x INT+ 2` |

The histogram bin counts are discretized and appended as integer tokens:
`INT+ 142 INT+ 98 INT+ 211 ...` (one per bin).

---

## Dataset Statistics

| Split       | Samples       | % of Total |
|-------------|---------------|------------|
| Train       | ~960,000      | 80%        |
| Validation  | ~120,000      | 10%        |
| Test        | ~120,000      | 10%        |

| Attribute                   | Value               |
|-----------------------------|---------------------|
| Total pairs generated        | ~1,470,000          |
| After validity filtering     | ~1,200,000 (81.6%)  |
| AST complexity range         | 2 – 17 nodes        |
| Mean AST complexity          | ~4.8 nodes          |
| Input token length (mean)    | ~35 tokens          |
| Output token length (mean)   | ~12 tokens          |
| Vocabulary size              | 32 tokens           |
| Generation time              | ~12 hours (1 CPU)   |

---

## Curriculum Learning Order

Training samples are sorted by AST complexity (easiest first).
The `CurriculumSampler` in `src/dataset.py` starts each run by exposing
only the simplest 30% of the dataset, gradually increasing to 100%
over the first 8 epochs. This has empirically stabilized early training.

---

## Reproducing the Dataset

To regenerate from scratch (requires ~12 hours on a single CPU):

```bash
python data/generate.py --n_samples 1500000 --output data/taylor_dataset.pkl
```

To create train/val/test splits from an existing dataset:

```bash
python data/generate.py --split_only --input data/taylor_dataset.pkl \
    --output data/data_splits.pkl
```
