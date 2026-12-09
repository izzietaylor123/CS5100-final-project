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


def split_note(token):
    """Split a note token into (kind, pitch, duration), or return None so that we can give partial credit for notes.

    e.g. "note-Bb4_eighth." -> ("note", "Bb4", "eighth.")
         "gracenote-C5_sixteenth" -> ("gracenote", "C5", "sixteenth")
    The duration keeps any dots / fermata, so "quarter" != "quarter.".
    """
    if token is None or not (token.startswith("note-") or token.startswith("gracenote-")):
        return None
    kind, rest = token.split("-", 1)
    if "_" not in rest:
        return None
    pitch, duration = rest.split("_", 1)
    return kind, pitch, duration


def token_score(reference, prediction):
    """How well a predicted token matches the true token.

    1 -> Exact match: The predicted token is identical to the true token.
    0.5 -> Partial match: For two notes of the same kind, give 0.5 for the right
    pitch and 0.5 for the right duration (so right pitch / wrong length = 0.5).
    0 -> No match: Fully wrong, missing, or extra token.
    """
    if reference is None or prediction is None:
        return 0
    if reference == prediction:
        return 1
    r, p = split_note(reference), split_note(prediction)
    if r is None or p is None or r[0] != p[0]:
        return 0
    return 0.5 * (r[1] == p[1]) + 0.5 * (r[2] == p[2])


def positional_accuracy(prediction, reference):
    """Compare two token lists section by section (position i vs position i).

    Each position is scored with token_score (1 for an exact match, 0.5 for a
    note with only the pitch or only the duration right, 0 otherwise).
    If one list is longer, its extra positions count as 0.
    Returns (accuracy, scores), where accuracy = sum(scores) / len(scores).
    """
    n = max(len(prediction), len(reference))
    scores = []
    for i in range(n):
        p = prediction[i] if i < len(prediction) else None
        r = reference[i] if i < len(reference) else None
        scores.append(token_score(r, p))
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

    Each aligned pair is scored with token_score: 1 for a match, 0.5 for a
    note with only the pitch or only the duration right, 0 otherwise (wrong,
    missing or extra). Returns (accuracy, pairs, scores).
    """
    pairs = align_tokens(prediction, reference)
    scores = [token_score(r, p) for r, p in pairs]
    return sum(scores) / max(len(scores), 1), pairs, scores


def split_flat_labels(flat_labels, label_lengths, id_to_token):
    """Undo collate_batch's flattening: one token list per sample."""
    out = []
    pos = 0
    for n in label_lengths.tolist():
        out.append([id_to_token[i] for i in flat_labels[pos:pos + n].tolist()])
        pos += n
    return out
