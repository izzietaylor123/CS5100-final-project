"""Turns model output back into symbols and measures accuracy."""

import torch


def greedy_decode(logits, lengths, id_to_token, blank=0):
    """Greedy CTC decoding.

    logits:  (B, T, C) model output
    lengths: (B,) valid timesteps per sample
    Returns a list of token lists, one per sample: take the best class at each
    timestep, collapse repeats, then drop blanks.
    """
    best = logits.argmax(dim=2).cpu()
    results = []
    for i in range(best.shape[0]):
        ids = best[i, : int(lengths[i])].tolist()
        tokens = []
        prev = None
        for idx in ids:
            if idx != prev and idx != blank:
                tokens.append(id_to_token[idx])
            prev = idx
        results.append(tokens)
    return results


def edit_distance(a, b):
    """Levenshtein distance between two token lists."""
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[len(b)]


def symbol_error_rate(predictions, references):
    """Total edit distance divided by total reference length."""
    errors = sum(edit_distance(p, r) for p, r in zip(predictions, references))
    total = sum(len(r) for r in references)
    return errors / max(total, 1)


def split_flat_labels(flat_labels, label_lengths, id_to_token):
    """Undo collate_batch's flattening: one token list per sample."""
    out = []
    pos = 0
    for n in label_lengths.tolist():
        out.append([id_to_token[i] for i in flat_labels[pos:pos + n].tolist()])
        pos += n
    return out
