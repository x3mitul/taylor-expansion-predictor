# Project Report

This folder contains the final compiled GSoC 2026 proposal submitted to ML4SCI for the FASEROH project.

## Files

| File                  | Description                                                        |
|-----------------------|--------------------------------------------------------------------|
| `project_report.pdf`  | Full GSoC 2026 proposal — includes technical details, evaluation results, training methodology, and 12-week timeline |

## Contents of the Report

1. **Introduction** — Contributor info, motivation for FASEROH
2. **Abstract** — Seq2Seq framing of histogram → symbolic function prediction  
3. **Technical Details** — Data generation, LSTM baseline, Transformer architecture, Multi-Beam + SymPy evaluation
4. **Deliverables & Timeline** — 12-week GSoC plan including curriculum learning, GoF integration, and documentation
5. **Other Information** — Academic background, past projects, challenges overcome, commitments

## Key Results (from the report)

- **LSTM Greedy:** 88.1% mathematical equivalence accuracy  
- **Transformer Greedy:** 85.8% mathematical equivalence accuracy  
- **Error Taxonomy:** 100% of Transformer failures were minor coefficient errors — zero syntax/structural failures  
- **Complexity Robustness:** Both models maintain >97% accuracy on low-complexity expressions (AST ≤ 5 nodes)
