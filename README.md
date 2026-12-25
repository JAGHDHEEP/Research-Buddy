# Research Buddy

Ask a research paper a question. Get the exact sentences that answer it, highlighted on the exact
page.

**[Open the app](https://jaghdheep.github.io/research-buddy-v2/)**. It starts with a sample paper,
so there is nothing to install, upload or sign up for.

![Research Buddy answering "Which corpus was used for pre-training?" with the sentence highlighted on page 5 of the BERT paper](docs/screenshot.png)

- **No API key needed.** Search runs on your own device. In the hosted version, Python itself runs
  inside the browser tab, so your papers are never uploaded.
- **You can check every answer.** Each result is copied word for word and highlighted on the page.
- **Several papers at once.** Search them together, or compare the best sentence from each.
- **AI answers are optional, and checked.** If you add a key, the best passages go to a language
  model, which writes an answer. It must quote the paper, and the app looks for each quote in the
  text. Invented quotes and changed numbers are marked "Not verified".

This is the second version of my
[first Research Buddy](https://github.com/JAGHDHEEP/Research-Buddy/tree/ecf2ee87fce6de20c565100ff68fa3867531fc35).
[What changed](#what-changed-since-the-first-version) is below.

## Use it

1. Open the app and add a paper in the sidebar: PDF, Word or text. Or try the sample first.
2. Type a question, or click one of the examples.
3. Read the three best sentences. The page beside them shows the first one highlighted. "Show page"
   opens the others.

With several papers, "Compare" shows the best sentence from each.

Ask in the words a paper would use. For the sample, "Which corpus was used for pre-training?" finds
the answer, and "What text did it learn from?" does not.

## Does it work?

I tested it on [QASPER](https://allenai.org/data/qasper), a public set of questions that
researchers asked about real papers, with the evidence marked by hand. The test part has
1,273 questions about 403 papers, none of them used for training or tuning. Every method may
return 4,000 characters, the amount the first version sent to the language model.

| Method | Evidence found |
| --- | --- |
| Random passages | 27.8% |
| First version's method, small embedding model | 62.5% |
| First version's method, transformer embeddings (bge-small) | 67.6% |
| Keyword search only (BM25) | 70.0% |
| Keywords + embeddings, equal weight | 73.4% |
| **Research Buddy: keywords + embeddings + trained ranker** | **78.0%** |

That is 10.4 points more than the first version's method (95% interval: 7.8 to 12.9). The app also
picks three sentences to show. At least one of them is marked evidence for 44.9% of the questions,
against 36.2% when picking the three most similar sentences. For AI answers the model gets 12,000
characters, and those hold 94.4% of the evidence.

**On real PDFs the numbers are lower.** QASPER comes as clean text, but people upload PDFs. So I also
ran the whole path, from the arXiv PDF to the result, on 100 of the test papers (326 questions):

| Real PDFs | Evidence found |
| --- | --- |
| First version's method, small embedding model | 49.4% |
| **Research Buddy** | **61.5%** |
| Upper limit: evidence that is in the PDF's text at all | 86.4% |

The upper limit is not 100% because the PDF on arXiv is often another version of the paper than the
one the evidence was marked in, and because tables or footnotes still interrupt some sentences.

The first version used OpenAI's `ada-002` embeddings, which need a paid key, so `bge-small` stands
in for them. It scores a little higher than `ada-002` on the public
[MTEB retrieval benchmark](https://huggingface.co/BAAI/bge-small-en-v1.5#evaluation). The test part
was run three times, once after each round of work, and nothing was tuned on it.
[How the testing works](docs/testing.md).

## How it works

```text
PDF, Word or text file
  │  document.py   clean the text and remember where each letter sits on the page
  │  headings.py   find the sections from bookmarks, fonts and numbering
  ▼
passages.py        cut into passages of whole sentences, leave out the reference list
  ▼
search.py          score passages by keywords (BM25) and by meaning (embeddings),
  │                then combine 11 signals with a small trained model (logistic regression)
  ▼
view.py            highlight the best sentences on the page
answer.py          optional: ask a language model, then look for its quotes in the paper
```

[How it works, in detail](docs/how-it-works.md) explains each step, the choices behind it and the
ideas that did not help. Two of them:

- **Small embeddings.** `embed.py` averages one stored vector per word piece. It is less accurate
  than a transformer, but it is a 7 MB file and needs only numpy, so it runs in a browser. Combined
  with keywords and the ranker, it beats the transformer used alone.
- **I removed a shortcut the model learned.** QASPER's question writers had read the abstract, so
  they never asked about it, and the ranker learned to avoid abstracts. That raised the score by
  about 2 points in cross-validation but is wrong for real readers, so abstracts are left out of
  training. "What is this paper about?" has its own simple rule instead.

## What changed since the first version

The first version was a Streamlit form around LangChain and OpenAI.

| | First version | Now |
| --- | --- | --- |
| Works today? | No. It calls `text-davinci-003`, which OpenAI shut down in January 2024 | Yes, without a key |
| API calls for a 12-page paper | 74 to load it, then 150 more per question, because every click embedded the whole paper again | 0 for search, 1 per question with AI answers on |
| Sources | Always lists all five retrieved chunks | The exact sentences, highlighted on the page |
| Checking the AI | None | Every quote and number is looked up in the paper |
| Dependencies | 98 pinned packages that no longer install on current Python | 4 packages, tested on Python 3.11 and 3.14 |
| Tests | None | 143 tests, 190 rounds of random input, and the hosted page in three browsers, on every change |
| Papers at once | One | Several |

I removed the "email me the answer" box. Anyone could use it to send email to any address from the
app's account. There is a download button instead.

### Two audits

When the new version worked, all of it was checked again, twice. The first audit read every line and
tried about 200 real PDFs. The second attacked the app with damaged files, random text and papers
from 12 other fields. Some of what they found:

- **Appendices were missing from the search.** Everything after "References" was treated as part of
  the reference list. For one paper that was 63% of its text.
- **Letters vanished.** "different" was read as "di erent", and in one paper of ten the formula
  letters were gone.
- **The quote check was too kind to numbers.** It ignored the decimal point, so 15 passed for 1.5.
- **Damaged pages stopped the app,** and a failed AI request was sent again on every click.
- **The error margins were too narrow.** Questions about the same paper succeed or fail together, so
  the bootstrap now draws whole papers, not single questions.

The full list is in [docs/audit.md](docs/audit.md). The fixes matter for the papers they affect. They
moved the average only a little: from 60.1% to 61.5% on unseen PDFs, and from 77.5% to 78.0% on
clean text.

## Limits

- It reads text, not images. Scanned papers need OCR first, and numbers in charts and large tables
  are skipped.
- It always shows the closest sentences, even when the paper does not answer the question. It warns
  you only when most of the question's key words are missing from the text.
- The quote check proves that the words are in the paper. It cannot prove that the model understood
  them, so read the highlighted sentence.
- The scores are for papers about language technology. Papers from other fields load and give
  sensible answers to general questions, but that was judged by reading, not measured.
- AI answers were tried with one small real model on a few questions. How good the answers of the
  large models are has not been measured.

## Run it yourself

```bash
pip install -r requirements.txt     # needs Python 3.11 or newer
streamlit run main.py
```

Tests and evaluation:

```bash
pip install -r requirements-dev.txt
pytest
python -m eval.run                 # the first table, except the transformer row (downloads 15 MB)
python -m eval.pdfs --papers 20    # the second table, on fewer papers (downloads them from arXiv)
python -m eval.train               # retrain the ranker
```

The hosted version needs no build step. [`index.html`](index.html) loads the same Python files with
[stlite](https://github.com/whitphx/stlite), so GitHub Pages can serve this repository as it is.

## Credits

Built with the help of an AI coding assistant, [Claude Code](https://claude.com/claude-code).

Code: [MIT](LICENSE). Embeddings:
[potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) (MIT), stored here with 8-bit
numbers. Data: [QASPER](https://allenai.org/data/qasper), Dasigi et al., 2021 (CC BY 4.0). Sample
paper: [BERT](https://aclanthology.org/N19-1423/), Devlin et al., 2019 (CC BY 4.0).
