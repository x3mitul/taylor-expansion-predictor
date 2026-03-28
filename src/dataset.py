"""
Dataset, tokenization, and curriculum sampling utilities for FASEROH.
"""
import random
import pickle
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm.auto import tqdm

from tokenizer import encode_tokens, PAD_IDX, SOS_IDX

SEED = 42


def _subtree_end(tokens, start):
    """Find the index right after the subtree rooted at `start` in prefix notation."""
    if start >= len(tokens):
        return start
    t = tokens[start]
    if t in ('INT+', 'INT-'):
        p = start + 1
        while p < len(tokens) and tokens[p] in '0123456789':
            p += 1
        return p
    if t == 'x':
        return start + 1
    UNARY_OPS = ['sin', 'cos', 'tan', 'exp', 'log', 'sqrt', 'sinh', 'cosh', 'tanh']
    BINARY_OPS = ['add', 'sub', 'mul', 'div', 'pow']
    if t in UNARY_OPS:
        return _subtree_end(tokens, start + 1)
    if t in BINARY_OPS:
        return _subtree_end(tokens, _subtree_end(tokens, start + 1))
    return start + 1


def augment_commutativity(tokens, prob=0.5):
    """Randomly swap operands of commutative add/mul operators for data augmentation."""
    toks = list(tokens)
    i = 0
    while i < len(toks):
        if toks[i] in ('add', 'mul') and random.random() < prob:
            ls = i + 1
            le = _subtree_end(toks, ls)
            re = _subtree_end(toks, le)
            toks = toks[:ls] + toks[le:re] + toks[ls:le] + toks[re:]
        i += 1
    return toks


class MathSeq2SeqDataset(Dataset):
    """
    PyTorch Dataset for (histogram, Taylor expansion) pairs.
    Pre-encodes all sequences at construction time for fast __getitem__.
    Supports on-the-fly commutativity augmentation.
    """

    def __init__(self, data, max_in, max_out, augment=False):
        self.max_in = max_in
        self.max_out = max_out
        self.augment = augment
        self.items = []

        for d in tqdm(data, desc='Encoding dataset', leave=False):
            enc = encode_tokens(d['input_tokens'], max_in)
            dec = encode_tokens(d['output_tokens'], max_out)
            if enc and dec:
                self.items.append((
                    torch.tensor(enc, dtype=torch.long),
                    torch.tensor(dec, dtype=torch.long),
                    list(d['input_tokens'])   # kept for augmentation
                ))
        print(f'  Kept {len(self.items):,} / {len(data):,} pairs')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        src_t, tgt_t, raw_in = self.items[idx]
        if self.augment:
            aug = augment_commutativity(raw_in)
            enc = encode_tokens(aug, self.max_in)
            if enc:
                src_t = torch.tensor(enc, dtype=torch.long)
        return src_t, tgt_t


class CurriculumSampler(Sampler):
    """
    Gradually exposes more of the training set (sorted by complexity)
    as training progresses, implementing curriculum learning.
    """

    def __init__(self, size, epochs=10, start=0.3):
        self.total = size
        self.epochs = epochs
        self.start = start
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e

    @property
    def active_size(self):
        f = (1.0 if self.epoch >= self.epochs
             else self.start + (1 - self.start) * (self.epoch / self.epochs))
        return max(1, int(f * self.total))

    def __len__(self):
        return self.active_size

    def __iter__(self):
        idx = list(range(self.active_size))
        random.shuffle(idx)
        return iter(idx)


def load_splits(splits_path):
    """Load train/val/test splits from a pickle file created during data generation."""
    with open(splits_path, 'rb') as f:
        splits = pickle.load(f)
    return splits['train_data'], splits['val_data'], splits['test_data']


def build_loaders(train_data, val_data, test_data,
                  max_in=100, max_out=150,
                  batch_size=128, curriculum_epochs=8):
    """Build DataLoaders for train/val/test with curriculum sampling."""
    train_ds = MathSeq2SeqDataset(train_data, max_in, max_out, augment=True)
    val_ds   = MathSeq2SeqDataset(val_data,   max_in, max_out)
    test_ds  = MathSeq2SeqDataset(test_data,  max_in, max_out)

    sampler = CurriculumSampler(len(train_ds), curriculum_epochs)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,   num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,   num_workers=0)

    return train_loader, val_loader, test_loader, sampler
