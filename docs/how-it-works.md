# How Research Buddy works

This page explains the code, for people who want to change it or ask about it. For what the app
does and how well, see the [README](../README.md).

```text
main.py                       the screen
research_buddy/document.py    a file becomes pages of clean text
research_buddy/headings.py    pages get sections
research_buddy/passages.py    sections become passages of whole sentences
research_buddy/embed.py       text becomes vectors
research_buddy/search.py      a question gets a ranked list of passages and sentences
research_buddy/view.py        a page becomes a picture with highlights
research_buddy/answer.py      optional: a language model answers, and its quotes are checked
research_buddy/words.py       word lists and spelling rules that several files share
index.html                    runs the same files inside a browser tab
```

## 1. Reading a file

A PDF does not store sentences. It stores letters at positions, so lines, columns, footnotes and page
numbers all have to be sorted out. `document.py` does this in a fixed order:

1. Read every character with its number in the PDF. That number is kept until the end, because it
   is what makes an exact highlight possible.
2. Repair what the PDF spoiled: letter pairs such as "ﬁ", accents printed beside their letter
   ("M¨uller"), and formula letters that are stored in two halves.
3. Rejoin words that a line break split. "transla-tion" loses its hyphen and "fine-tuned" keeps it.
   The rest of the paper usually shows which spelling is right.
4. Drop page numbers, running headers and the long number rows of tables and charts.
5. Move a footnote that interrupts a sentence to the end of that stretch of text.

Word files are read from their XML with the standard library. Text and Markdown files need little work.

## 2. Finding the sections

Sections tell the reader where a sentence comes from, and the reference list has to stay out of the
search because it matches many questions and answers none. `headings.py` trusts, in this order:

1. what the file says itself: PDF bookmarks, Word heading styles, Markdown `#` lines;
2. lines that look like a heading and are set in a font that stands out;
3. in plain text, numbers that follow on from each other (2, 2.1, 3).

"3 Layers" can be a heading or a table row. It counts as a heading only if 3 can come next.

## 3. Cutting the text into passages

A passage is a few whole sentences, about 400 characters, and never crosses a page or a section. So
every result has one page and one section to point at. If a page break cuts a sentence in two, both
halves remember each other, and the app shows the sentence whole.

Passages do not overlap. Overlap is common advice, but it lowered the score here: repeated text uses
up room that another passage could have had.

## 4. Searching

Every passage gets two basic scores: **keywords** (BM25, where rare words count more) and **meaning**
(the similarity of two vectors). Then a small trained model, a logistic regression, combines 11
signals into one number. These are its weights. The signals are scaled first, so the weights can be
compared.

| Signal | Weight |
| --- | --- |
| Meaning of the passage | +0.33 |
| Keywords, compared with the best passage | +0.27 |
| Is in a section about related work | −0.27 |
| Length | +0.26 |
| Keywords in the passages next to it | +0.21 |
| Contains numbers | +0.20 |
| Is in a section about data or experiments | +0.20 |
| Keywords, compared with the average | +0.19 |
| Meaning of the section's heading | +0.18 |
| Meaning of its best sentence | +0.17 |
| Contains numbers, when the question asks for one | +0.08 |

A second model with 4 signals picks the sentences to show. Both were trained on QASPER's training
papers with `python -m eval.train`.

**The vectors.** `embed.py` uses a static embedding model: one stored vector per word piece, and a
text is the average of its pieces. That is less accurate than a transformer, but it is a 7 MB file
that needs only numpy, so it runs in a browser.

**Three plain rules** cover what the training data does not teach:

- *"What is this paper about?"* QASPER's question writers had read the abstract, so they never asked
  about it, and the model learned to avoid abstracts. Abstracts are now left out of the training, and
  a rule looks for sentences where the authors say what they do.
- *"What are the limitations?"* The word is also used for the limits of hardware and of other
  people's work. A rule prefers sections with that title and sentences where the authors admit
  something.
- *Table rows.* Text with hardly any small words, such as "the" and "of", is moved down.

## 5. Checking a language model

This part is optional and needs an API key. The model gets the best passages (12,000 characters) and
must return each claim with a quote. Then `answer.py` checks, with ordinary string matching:

- The quote must be in the paper, word for word. Case, spacing and most punctuation are ignored,
  but "1.5" is not "15" and "−2" is not "2".
- Every number in the claim must be near the quote.
- A quote may skip text with "...", if the parts are in the right order and close together.

A claim that fails is still shown, marked "Not verified" with the reason.

**What this cannot catch:** a real quote that does not support the claim. In one test, a small model
quoted a sentence about a 24.3% better AUC (a measure of accuracy) and wrote that "accuracy and
interpretability" got better. The quote was real, so the check passed. That is why the app shows the
page next to the claim.

**What it is strict about:** a small copying mistake in a quote also fails. In the same test, the model
wrote "state-of-the-theart", and the claim was marked "Not verified". That is on purpose. If small
differences were allowed, a changed "not" could slip through.

## 6. The hosted version

GitHub Pages only serves files. It cannot run Python. So `index.html` loads
[stlite](https://github.com/whitphx/stlite), which is Streamlit on a copy of Python compiled for the
browser, and gives it the same `main.py` that `streamlit run` uses. There is no build step and no
second version of the code.

What leaves the reader's device:

| | Sent to |
| --- | --- |
| The papers and questions, without a key | Nobody |
| Requests for Python and its packages, at the start | jsDelivr and PyPI |
| With a key: the question and the best passages | The service the reader chose (Groq or OpenAI) |

The key is kept in memory until the tab is closed.

## Ideas that did not help

| Idea | Result |
| --- | --- |
| Passages that overlap | Lower score |
| Ten more signals, or gradient boosting instead of logistic regression | No gain that held up on both sets of papers it was tried on |
| Saying "the answer is not in this paper" with confidence | Search scores tell this barely better than guessing (AUC 0.57). The app only points out when most of the question's key words are missing. |
| Moving captions, appendices or text with few letters down | No clear gain on 597 questions about real PDFs |

## Where to change what

| To change | Look at |
| --- | --- |
| The sample paper and its questions | `SAMPLE...` at the top of `main.py` |
| Another AI service with an OpenAI-style API | `PROVIDERS` in `answer.py` |
| How long a passage is | `TARGET_CHARS` in `passages.py`, then retrain |
| The signals | `PASSAGE_FEATURES` and `passage_features` in `search.py`, then retrain |
| A new file in `research_buddy/` | Also list it in `index.html`. A test fails if you forget. |
