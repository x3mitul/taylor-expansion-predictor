"""
Utility functions: checkpointing, plotting, and training helpers.
"""
import os
import time
import torch
import matplotlib.pyplot as plt


# ─── Checkpointing ────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, epoch, val_loss, path):
    """Save model + optimizer state to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch':      epoch,
        'val_loss':   val_loss,
        'model':      model.state_dict(),
        'optimizer':  optimizer.state_dict(),
    }, path)
    print(f'  [Checkpoint] Saved to {path}  (val_loss={val_loss:.4f})')


def load_checkpoint(model, path, optimizer=None, device='cpu'):
    """Load model (and optionally optimizer) state from checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model'])
    if optimizer and 'optimizer' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer'])
    print(f'  [Checkpoint] Loaded from {path}  (epoch={ckpt["epoch"]}, val_loss={ckpt["val_loss"]:.4f})')
    return ckpt['epoch'], ckpt['val_loss']


# ─── Plotting ─────────────────────────────────────────────────────────────────

def plot_training_curves(history, save_path='results/plots/training_curves.png'):
    """
    Plot train/val loss curves over epochs.

    Args:
        history: dict with keys 'train_loss', 'val_loss' (lists)
        save_path: path to save the figure
    """
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    epochs = range(1, len(history['train_loss']) + 1)
    ax.plot(epochs, history['train_loss'], 'b--', label='Train Loss', linewidth=1.5)
    ax.plot(epochs, history['val_loss'],   'b-',  label='Val Loss',   linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Cross-Entropy Loss', fontsize=12)
    ax.set_title('Training Convergence', fontsize=14)
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.show()
    print(f'Saved training curve to {save_path}')


def plot_performance_bar(results_dict, save_path='results/plots/performance.png'):
    """
    Plot a grouped bar chart comparing Exact-Match vs Math-Equiv across models/configs.

    Args:
        results_dict: {label: {'exact_match': float, 'math_equiv': float}}
    """
    import numpy as np
    labels = list(results_dict.keys())
    exact  = [results_dict[l]['exact_match'] * 100 for l in labels]
    equiv  = [results_dict[l]['math_equiv']  * 100 for l in labels]

    x = np.arange(len(labels)); w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    b1 = ax.bar(x - w/2, exact, w, label='Exact Match',      color='#2196F3', alpha=0.9)
    b2 = ax.bar(x + w/2, equiv, w, label='Math Equivalent',  color='#4CAF50', alpha=0.9)

    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Accuracy (%)'); ax.set_ylim(0, 105)
    ax.set_title('Final Performance Comparison: Model Configurations', fontsize=13)
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.show()
    print(f'Saved performance chart to {save_path}')


# ─── Timer ────────────────────────────────────────────────────────────────────

class Timer:
    """Simple wall-clock timer for profiling training steps."""

    def __init__(self):
        self._start = time.time()

    def elapsed(self):
        return time.time() - self._start

    def elapsed_str(self):
        s = int(self.elapsed())
        return f'{s // 3600:02d}h {(s % 3600) // 60:02d}m {s % 60:02d}s'
