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


def positional_accuracy(prediction, reference):
    """Compare two token lists section by section (position i vs position i).

    Each position scores 1 if the tokens match exactly and 0 if they don't.
    If one list is longer, its extra positions count as 0.
    Returns (accuracy, scores), where accuracy = sum(scores) / len(scores).
    """
    n = max(len(prediction), len(reference))
    scores = []
    for i in range(n):
        p = prediction[i] if i < len(prediction) else None
        r = reference[i] if i < len(reference) else None
        scores.append(1 if p is not None and p == r else 0)
    return sum(scores) / max(n, 1), scores


def align_tokens(prediction, reference):
    """Line up two token lists so one extra/missing token doesn't make the rest of the comparison look wrong.

    Builds the full edit-distance table, then walks back from the end to see
    which step produced each cell. Returns a list of (true, predicted) pairs,
    where None marks a gap:
        (r, p)    same position (match if r == p, otherwise a wrong symbol)
        (r, None) the model missed a true token (deletion)
        (None, p) the model added an extra token (insertion)
    """
    n, m = len(reference), len(prediction)
    # dist[i][j] = edits to turn prediction[:j] into reference[:i]
    dist = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dist[i][0] = i
    for j in range(m + 1):
        dist[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if reference[i - 1] == prediction[j - 1] else 1
            dist[i][j] = min(dist[i - 1][j] + 1,         # missed token
                             dist[i][j - 1] + 1,         # extra token
                             dist[i - 1][j - 1] + cost)  # match / wrong token

    # walk back from the bottom-right corner, preferring diagonal steps
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if reference[i - 1] == prediction[j - 1] else 1
            if dist[i][j] == dist[i - 1][j - 1] + cost:
                pairs.append((reference[i - 1], prediction[j - 1]))
                i, j = i - 1, j - 1
                continue
        if i > 0 and dist[i][j] == dist[i - 1][j] + 1:
            pairs.append((reference[i - 1], None))
            i -= 1
        else:
            pairs.append((None, prediction[j - 1]))
            j -= 1
    pairs.reverse()
    return pairs


def aligned_accuracy(prediction, reference):
    """Like positional_accuracy, but scores sections after aligning them.

    Each aligned pair scores 1 if the tokens match and 0 otherwise (wrong,
    missing or extra). Returns (accuracy, pairs, scores).
    """
    pairs = align_tokens(prediction, reference)
    scores = [1 if r is not None and r == p else 0 for r, p in pairs]
    return sum(scores) / max(len(scores), 1), pairs, scores


def split_flat_labels(flat_labels, label_lengths, id_to_token):
    """Undo collate_batch's flattening: one token list per sample."""
    out = []
    pos = 0
    for n in label_lengths.tolist():
        out.append([id_to_token[i] for i in flat_labels[pos:pos + n].tolist()])
        pos += n
    return out
