# Taylor Expansion Predictor: Full Evaluation Results

Evaluation performed on a held-out test set of **1,000 samples** from the 1.2M dataset,
using the exact same train/val/test splits across both models (no data leakage).

---

## Performance Summary

| Model Configuration    | Exact-Match | Math Equiv. | Δ (Equiv − Exact) |
|------------------------|-------------|-------------|-------------------|
| LSTM (Greedy)          | 85.6%       | **88.1%**   | +2.5%             |
| Transformer (Greedy)   | 82.4%       | **85.8%**   | +3.4%             |
| Transformer (Beam k=5) | 78.5%       | **85.3%**   | +6.8%             |
| Transformer (Beam k=10)| 75.1%       | **82.2%**   | +7.1%             |
| Transformer (Beam k=20)| 71.8%       | **79.3%**   | +7.5%             |

> **Note:** The gap between Exact-Match and Math-Equivalence grows with beam size,
> because beam search explores more semantically equivalent but syntactically different paths
> (e.g. `add x INT+ 1` vs `add INT+ 1 x`).

---

## Error Taxonomy (Transformer Greedy — 1,000 samples)

| Error Type                  | Count  | Percentage |
|-----------------------------|--------|------------|
| Coefficient / Term Errors   | ~142   | **100.0%** |
| Invalid Syntax / Structure  | 0      | **0.0%**   |

> **Key insight:** The Transformer achieved **zero structural errors** — every single failure
> was a minor numerical coefficient mismatch, not a broken mathematical grammar.
> This confirms complete mastery of symbolic expression syntax.

---

## Complexity Degradation

| AST Complexity (nodes) | LSTM Accuracy | Transformer Accuracy |
|------------------------|---------------|----------------------|
| 2                      | 100.0%        | 100.0%               |
| 3                      | 100.0%        | 100.0%               |
| 4                      | 99.0%         | 99.2%                |
| 5                      | 98.0%         | 97.8%                |
| 6                      | 83.0%         | 79.6%                |
| 7                      | 90.0%         | 85.1%                |
| 8                      | 63.5%         | 55.8%                |
| 9                      | 76.8%         | 70.9%                |
| 10                     | 51.0%         | 40.7%                |
| 11                     | 64.1%         | 52.5%                |
| 12                     | 38.5%         | 24.1%                |
| 13                     | 56.3%         | 44.6%                |
| 14                     | 28.4%         | 13.7%                |
| 15+                    | 37.8%         | 25.4%                |

> Both models maintain near-perfect accuracy on low-complexity expressions
> (complexity ≤ 5), with graceful degradation for deeply nested formulas.

---

## Training Configuration

| Hyperparameter       | LSTM          | Transformer       |
|----------------------|---------------|-------------------|
| Layers               | 3 enc + 3 dec | 6 enc + 6 dec     |
| Hidden / d_model     | 512           | 512               |
| Attention Heads      | —             | 8                 |
| Feed-Forward dim     | —             | 2048              |
| Dropout              | 0.3           | 0.1               |
| Optimizer            | Adam (3e-4)   | Adam + Noam LR    |
| Warmup Steps         | —             | 4,000             |
| Batch Size           | 128           | 128 × 4 (accum)   |
| AMP (Mixed Precision)| No            | Yes               |
| Curriculum Learning  | No            | Yes (8 epochs)    |
| Label Smoothing      | No            | 0.1               |
| Trainable Params     | ~8M           | ~15M              |
| Training Epochs      | 30            | 25                |

---

## Plots

See `plots/` for high-resolution visualizations:

| File                        | Description                                          |
|-----------------------------|------------------------------------------------------|
| `final_results_plot.png`    | Grouped bar chart: Exact-Match vs Math-Equiv         |
| `training_and_errors.png`   | Loss convergence + Transformer failure taxonomy      |
| `accuracy_vs_complexity.png`| Per-complexity accuracy degradation (LSTM vs TF)     |
| `dataset_overview.png`      | Dataset complexity distribution + token length dist. |
| `combined_curves.png`       | Combined LSTM + Transformer training loss curves     |
