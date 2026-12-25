# How Research Buddy is tested

```bash
pip install -r requirements-dev.txt
pytest                                  # everything except the browser, about 20 seconds
ruff check . && ruff format --check .   # style

pip install playwright && playwright install chromium
pytest tests/test_hosted_page.py        # the hosted page in a real browser
```

GitHub runs all of this on every pull request and on every change to `main`: on Python 3.11 and 3.14,
and with the hosted page in Chromium, Firefox and WebKit (the engine of Safari).

## Four kinds of tests

**Ordinary tests** (145) check one behaviour each, from "a hyphen at a line break" to the whole app.
Every bug listed in [audit.md](audit.md) that could come back has one.

**Random input** (190 rounds, `test_random_input.py`). Nonsense text, nonsense AI replies and damaged
PDFs go through the app. The tests do not know the right answer, but some promises must always hold:
nothing crashes, no letter is lost when text is cut into sentences, and every highlight points inside
the page. Longer runs of the same idea found crashes, and real quotes that the check rejected.

**Browser tests** (7, `test_hosted_page.py`) use the hosted page as a reader would: ask, turn pages,
upload files, compare papers, get a checked AI answer (the service is simulated, so no key is needed),
open it at phone size, and see a clear message when a download fails.

**Numbers in the README** are compared with the result files, so they cannot go out of date.

## Measuring the search

[QASPER](https://allenai.org/data/qasper) has questions that researchers asked about real papers, and
the sentences that answer them, marked by hand. The score is the share of those marked characters
that a search returns when it may return 4,000 characters. If several people marked a question, the
best match counts.

```bash
python -m eval.run                 # clean text from QASPER (downloads 15 MB)
python -m eval.pdfs --papers 20    # the real PDFs from arXiv, on fewer papers
python -m eval.train               # train the ranker again
```

`eval.run` compares the search methods. `eval.pdfs` tests the whole path, because clean text hides
every mistake made while reading a PDF.

Rules that keep the numbers honest:

- **Three sets of papers.** The ranker is trained on the training papers. Choices are made on the
  development papers. The test papers are only for the final numbers.
- **The same room for every method.** A search that returns more text finds more evidence, so all of
  them get 4,000 characters, the amount the first version used.
- **Whole papers in the error margins.** Questions about one paper succeed or fail together. The
  bootstrap draws papers, not questions, which gives wider and more honest intervals.
- **The test set was only run when a round of work was finished:** three times on clean text and four
  times on real PDFs. Nothing was tuned on it.

## What the numbers do not show

- They measure whether the evidence is *found*, not whether an answer is right.
- All scored papers are about language technology. 36 papers from 12 other fields, from astronomy to
  economics, were only checked by reading the results: all of them loaded in under 4 seconds, and
  "What does this paper propose?" gave a sensible sentence for about 33 of them. Questions that do not
  fit a paper, such as "Which datasets were used?" for a theory paper, still get the closest text, not
  a "no".
- AI answers were tried with one small real model (Qwen3 4B) on 12 questions about real PDFs. All 12
  replies could be read. The check accepted 22 of the 24 claims. It rejected 2 because the model had
  miscopied "state-of-the-art". That shows that the check works, not how good the answers of a large
  model are.
