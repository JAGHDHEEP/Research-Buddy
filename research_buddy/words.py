"""Break text into words, the same way everywhere, so that a question can match a paper."""

from __future__ import annotations

import re
import unicodedata

# Some PDFs store "fi" and its relatives as one character. Unicode has none for "tt" and "Th",
# so these two are codes that no text can contain.
TT, TH = "\ufdd0", "\ufdd1"
LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
# The "T" of a formula can be a character of its own, which nobody can type into a question.
MATH_LETTERS = {
    char: unicodedata.normalize("NFKC", char)
    for char in ("\u210e", *map(chr, range(0x1D400, 0x1D800)))
}
TO_LETTERS = str.maketrans(LIGATURES | MATH_LETTERS | {TT: "tt", TH: "Th"})
# Chinese, Japanese and Korean are written without spaces, so there each character counts.
CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af"
WORD = re.compile(rf"[{CJK}]|(?:(?![{CJK}])[^\W_])+")

STOPWORDS = set(
    "a an and are as at author authors be been by can could did do does for from had has have "
    "how i if in into is it its of on or our paper that the their them then there these they "
    "this those to use used using was we were what when where which who whom why will with "
    "would you your".split()
)


def count_words(text: str) -> int:
    return len(text.split()) + len(re.findall(f"[{CJK}]", text)) // 2


def plain(text: str) -> str:
    """Lower case, without accents: "Naïve" becomes "naive"."""
    text = unicodedata.normalize("NFD", text.translate(TO_LETTERS).lower())
    return "".join(char for char in text if unicodedata.category(char) != "Mn")


def keywords(text: str) -> list[str]:
    return [stem(word) for word in WORD.findall(plain(text)) if word not in STOPWORDS]


def stem(word: str) -> str:
    """Trim endings so that tune, tuned, tunes and tuning all match (Porter 1980, short form)."""
    if len(word) <= 3 or not word.isascii() or not word.isalpha():
        return word
    if word.endswith("sis") and len(word) > 5:  # "analysis" and "analyses"
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is", "ias")):
        word = word[:-1]
    for ending in ("ing", "ed"):
        root = word.removesuffix(ending)
        if root != word and len(root) >= 3 and re.search("[aeiouy]", root) and root[-1] != "e":
            word = root
            if word[-1] == word[-2] and word[-1] not in "lsz":  # "stopped" -> "stop"
                word = word[:-1]
            break
    if word.endswith("y") and len(word) > 3:
        word = word[:-1] + "i"
    elif word.endswith("ie") or (word.endswith("e") and len(word) > 3):
        word = word[:-1]
    return word
