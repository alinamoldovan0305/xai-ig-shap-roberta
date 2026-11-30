import numpy as np

# very frequent words are not changed (a typo in "the" says little)
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "has", "was",
    "were", "are", "but", "not", "you", "its", "his", "her", "they", "them",
    "there", "their", "been", "into", "than", "then", "also", "just", "what",
}


def typo(text, rng, n_words=1, min_len=4):
    """Return (perturbed_text, changed_word_indices) or (None, []) if impossible."""
    words = text.split()

    def swap_positions(w):
        # inner positions j where swapping w[j] and w[j+1] really changes the word
        # (first and last letter stay in place)
        return [j for j in range(1, len(w) - 2) if w[j] != w[j + 1]]

    candidates = [i for i, w in enumerate(words)
                  if w.isalpha() and len(w) >= min_len and w.lower() not in STOPWORDS
                  and swap_positions(w)]
    if not candidates:
        return None, []

    chosen = rng.choice(candidates, size=min(n_words, len(candidates)), replace=False)
    for i in chosen:
        w = list(words[i])
        j = int(rng.choice(swap_positions(words[i])))
        w[j], w[j + 1] = w[j + 1], w[j]
        words[i] = "".join(w)
    return " ".join(words), sorted(int(i) for i in chosen)