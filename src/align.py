import re

import numpy as np


def word_spans(text):
    """Character spans (start, end) of every whitespace-separated word."""
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def words_of(text):
    return [text[s:e] for s, e in word_spans(text)]


def _word_index(spans, pos):
    """Index of the word that contains character position pos (or None)."""
    for j, (s, e) in enumerate(spans):
        if s <= pos < e:
            return j
    return None


def offsets_to_words(text, offsets, token_scores):
    """IG: sum token scores per word using the tokenizer's offset mapping.

    Special tokens (<s>, </s>) have offset (0, 0) and are skipped.
    """
    spans = word_spans(text)
    out = np.zeros(len(spans))
    for (s, e), v in zip(offsets, token_scores):
        if e <= s:
            continue
        j = _word_index(spans, s)
        if j is not None:
            out[j] += v
    return out


def pieces_to_words(text, pieces, piece_scores):
    """SHAP: sum scores of the text pieces returned by the SHAP masker.

    The pieces appear in order, so each one is searched in the text
    after the previous one. Returns (word_scores, n_unmatched_pieces).
    """
    spans = word_spans(text)
    out = np.zeros(len(spans))
    cursor, last, unmatched = 0, 0, 0
    for piece, v in zip(pieces, piece_scores):
        p = str(piece).strip()
        if not p:
            continue
        pos = text.find(p, cursor)
        if pos < 0:
            # characters such as ’ or — are split into several byte tokens
            # that all show the same character, so look again from the last match
            pos = text.find(p, last)
        if pos < 0:
            unmatched += 1
            continue
        last, cursor = pos, max(cursor, pos + len(p))
        j = _word_index(spans, pos)
        if j is not None:
            out[j] += v
    return out, unmatched