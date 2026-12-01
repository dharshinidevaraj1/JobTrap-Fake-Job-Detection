
import re
from collections import Counter

PAD, UNK = "<PAD>", "<UNK>"


def tokenize(text):
    text = str(text or "").lower()

    # Replace URLs
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)

    # Remove unwanted characters; hyphen is escaped correctly
    text = re.sub(r"[^a-z0-9@._$%+\- ]", " ", text)

    return re.sub(r"\s+", " ", text).strip().split()


def build_vocab(texts, max_vocab=50000):
    counts = Counter(
        token
        for text in texts
        for token in tokenize(text)
    )

    vocab = {PAD: 0, UNK: 1}

    for token, count in counts.most_common(max_vocab - 2):
        vocab[token] = len(vocab)

    return vocab


def encode(text, vocab, max_len=300):
    ids = [
        vocab.get(token, vocab[UNK])
        for token in tokenize(text)[:max_len]
    ]

    ids = ids or [vocab[UNK]]

    return ids + [0] * (max_len - len(ids))
