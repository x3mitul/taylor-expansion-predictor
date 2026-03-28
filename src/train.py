"""
Training script for FASEROH Seq2Seq models.

Usage:
    python src/train.py --model transformer --epochs 25 --use_amp
    python src/train.py --model lstm        --epochs 30
"""
import os
import sys
import math
import time
import random
import argparse
import pickle
from collections import defaultdict

import torch
import torch.nn as nn

# Allow imports from src/
sys.path.insert(0, os.path.dirname(__file__))

from tokenizer import VOCAB_SIZE, PAD_IDX
from dataset   import load_splits, build_loaders
from utils     import save_checkpoint, Timer
from models    import get_model


# ─── Noam LR schedule (Vaswani et al.) ───────────────────────────────────────

def noam_lambda(step, d_model=512, warmup=4000):
    step = max(step, 1)
    return (d_model ** -0.5) * min(step ** -0.5, step * warmup ** -1.5)


# ─── Single training epoch ────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, scheduler, criterion,
                scaler, device, use_amp=True, accum=4, clip=1.0):
    model.train()
    total_loss, n = 0.0, 0
    optimizer.zero_grad()

    for i, (src, tgt) in enumerate(loader):
        src, tgt = src.to(device), tgt.to(device)
        with torch.amp.autocast('cuda', enabled=use_amp):
            logits = model(src, tgt[:, :-1])
            loss   = criterion(logits.reshape(-1, logits.size(-1)),
                               tgt[:, 1:].reshape(-1)) / accum

        scaler.scale(loss).backward()

        if (i + 1) % accum == 0 or (i + 1) == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scheduler:
                scheduler.step()

        total_loss += loss.item() * accum
        n += 1

    return total_loss / max(n, 1)


# ─── Validation epoch ─────────────────────────────────────────────────────────

@torch.no_grad()
def validate(model, loader, criterion, device, use_amp=True):
    model.eval()
    total_loss, n = 0.0, 0
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        with torch.amp.autocast('cuda', enabled=use_amp):
            logits = model(src, tgt[:, :-1])
            loss   = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Train FASEROH Seq2Seq model')
    parser.add_argument('--model',        type=str,   default='transformer', choices=['transformer', 'lstm'])
    parser.add_argument('--epochs',       type=int,   default=25)
    parser.add_argument('--batch_size',   type=int,   default=128)
    parser.add_argument('--splits_path',  type=str,   default='data/data_splits.pkl')
    parser.add_argument('--use_amp',      action='store_true')
    parser.add_argument('--patience',     type=int,   default=5)
    parser.add_argument('--save_dir',     type=str,   default='checkpoints')
    parser.add_argument('--d_model',      type=int,   default=512)
    parser.add_argument('--nhead',        type=int,   default=8)
    parser.add_argument('--n_enc',        type=int,   default=6)
    parser.add_argument('--n_dec',        type=int,   default=6)
    parser.add_argument('--d_ff',         type=int,   default=2048)
    args = parser.parse_args()

    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = args.use_amp and torch.cuda.is_available()
    print(f'Device: {device} | AMP: {use_amp}')

    # Load data
    print(f'Loading splits from {args.splits_path} ...')
    train_data, val_data, test_data = load_splits(args.splits_path)
    train_loader, val_loader, _, sampler = build_loaders(
        train_data, val_data, test_data, batch_size=args.batch_size
    )

    # Build model
    if args.model == 'transformer':
        model = get_model('transformer',
                          vocab_size=VOCAB_SIZE, d_model=args.d_model, nhead=args.nhead,
                          n_enc=args.n_enc, n_dec=args.n_dec, d_ff=args.d_ff).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda s: noam_lambda(s, args.d_model))
    else:
        model = get_model('lstm', vocab_size=VOCAB_SIZE).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        scheduler = None

    print(f'Model: {model}')

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.1)
    scaler    = torch.amp.GradScaler('cuda', enabled=use_amp)
    timer     = Timer()
    best_val, patience_ctr = float('inf'), 0
    history   = defaultdict(list)

    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch - 1)

        train_loss = train_epoch(model, train_loader, optimizer, scheduler,
                                 criterion, scaler, device, use_amp)
        val_loss   = validate(model, val_loader, criterion, device, use_amp)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        print(f'Epoch {epoch:3d}/{args.epochs} | '
              f'Train: {train_loss:.4f} | Val: {val_loss:.4f} | '
              f'Time: {timer.elapsed_str()}')

        if val_loss < best_val:
            best_val = val_loss
            patience_ctr = 0
            save_checkpoint(model, optimizer, epoch, val_loss,
                            path=os.path.join(args.save_dir, f'best_{args.model}.pt'))
        else:
            patience_ctr += 1
            if patience_ctr >= args.patience:
                print(f'Early stopping at epoch {epoch}.')
                break

    print(f'\nTraining complete. Best val loss: {best_val:.4f}')


if __name__ == '__main__':
    main()
