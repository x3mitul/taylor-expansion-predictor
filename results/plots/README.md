# Evaluation Plots

All plots generated from `notebooks/taylor-evaluation.ipynb` on a 10,000-sample subset of the test set.

| File                         | Description                                                                 |
|------------------------------|-----------------------------------------------------------------------------|
| `final_results_plot.png`     | Grouped bar chart comparing Exact-Match and SymPy Mathematical Equivalence across all model/beam configurations |
| `training_and_errors.png`    | Left: Cross-entropy loss convergence over 20 epochs for both models. Right: Pie chart of Transformer failure taxonomy (100% coefficient errors, 0% syntax errors) |
| `accuracy_vs_complexity.png` | Per-complexity Exact-Match accuracy for LSTM vs Transformer, showing graceful degradation on deeply nested ASTs |
| `dataset_overview.png`       | Left: AST complexity distribution across the 1.2M dataset. Right: Input vs output token sequence length histogram |
| `combined_curves.png`        | Overlay of LSTM and Transformer training/validation loss curves             |
