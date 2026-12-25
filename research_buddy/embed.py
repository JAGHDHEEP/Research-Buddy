"""Sentence vectors without PyTorch, a GPU or an API key.

The vectors come from a *static* embedding model (minishlab/potion-base, MIT licence):
a table with one vector per word piece. A text's vector is the average of its pieces'
vectors, so all this needs is a tokenizer, a table lookup and numpy. That is why the
same code runs on a laptop and inside a browser tab.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .words import CJK, plain

MODEL_FILE = Path(__file__).parent / "model" / "embeddings.npz"
WORD = re.compile(rf"[{CJK}]|(?:(?![{CJK}])\w)+|[^\w\s]")


class Embedder:
    def __init__(self, path: Path = MODEL_FILE):
        with np.load(path) as model:
            # Stored as 8-bit integers plus one scale per row: a quarter of the size.
            self.table = model["vectors"].astype(np.float32) * model["scales"][:, None]
            self.vocab = {piece: i for i, piece in enumerate(str(model["vocab"]).split("\n"))}
        self._pieces = lru_cache(maxsize=50_000)(self._split_word)

    def embed(self, texts: list[str]) -> np.ndarray:
        """One unit-length row per text, so a dot product is the cosine similarity."""
        out = np.zeros((len(texts), self.table.shape[1]), dtype=np.float32)
        for row, text in enumerate(texts):
            if ids := self.tokenize(text):
                out[row] = self.table[ids].mean(axis=0)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    def tokenize(self, text: str) -> list[int]:
        words = WORD.findall(plain(text).replace("_", " _ "))
        return [i for word in words for i in self._pieces(word)]

    def _split_word(self, word: str) -> tuple[int, ...]:
        """WordPiece: take the longest known prefix, then continue with the rest."""
        if len(word) > 100:
            return ()  # not a word, and slow to take apart
        ids, start = [], 0
        while start < len(word):
            for end in range(len(word), start, -1):
                piece = word[start:end] if start == 0 else "##" + word[start:end]
                if piece in self.vocab:
                    ids.append(self.vocab[piece])
                    start = end
                    break
            else:
                return ()  # no way to spell this word with the pieces we have
        return tuple(ids)
