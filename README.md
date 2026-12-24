# Research Buddy

Ask a research paper a question. Get the exact sentences that answer it, highlighted on the exact
page.

**[Open the app](https://jaghdheep.github.io/Research-Buddy/)**. It starts with a sample paper, so
there is nothing to install, upload or sign up for.

![Research Buddy answering "Which corpus was used for pre-training?" with the sentence highlighted on page 5 of the BERT paper](docs/screenshot.png)

- **No API key needed.** Search runs on your own device. In the hosted version, Python itself runs
  inside the browser tab, so your papers are never uploaded.
- **You can check every answer.** Each result is copied word for word and highlighted on the page.
- **AI answers are optional, and checked.** If you add a key, a language model writes an answer. It
  must quote the paper, and the app looks for each quote in the text. Invented quotes and changed
  numbers are marked "Not verified".

## Does it work?

I tested it on [QASPER](https://allenai.org/data/qasper), a public set of questions that
researchers asked about real papers, with the evidence marked by hand. These are 1,273 questions
about 416 papers that were not used for training or tuning. Every method may return 4,000
characters, the amount the first version sent to the language model.

| Method | Evidence found |
| --- | --- |
| Random passages | 27.1% |
| First version's method, small embedding model | 62.5% |
| First version's method, transformer embeddings (bge-small) | 67.6% |
| Keyword search only (BM25) | 68.9% |
| Keywords + embeddings, equal weight | 72.9% |
| **Research Buddy: keywords + embeddings + trained ranker** | **77.5%** |

That is 9.9 points more than the first version's method (95% interval: 7.3 to 12.4). The app also
picks three sentences to show. At least one of them is marked evidence for 44.1% of the questions,
against 36.3% when picking the three most similar sentences.

The first version used OpenAI's `ada-002` embeddings, which need a paid key, so `bge-small` stands
in for them. It scores a little higher than `ada-002` on the public
[MTEB retrieval benchmark](https://huggingface.co/BAAI/bge-small-en-v1.5#evaluation).

## How it works

```text
PDF, Word or text file
  │  document.py   clean the text, find section headings, remember where each letter sits
  ▼
passages.py        cut into passages of whole sentences, leave out the reference list
  ▼
search.py          score passages by keywords (BM25) and by meaning (embeddings),
  │                then combine 11 signals with a small trained model (logistic regression)
  ▼
view.py            highlight the best sentences on the page
answer.py          optional: ask a language model, then look for its quotes in the paper
```

Some choices worth explaining:

- **Small embeddings.** `embed.py` averages one stored vector per word piece. It is less accurate
  than a transformer, but it is a 7 MB file and needs only numpy, so it runs in a browser. Combined
  with keywords and the ranker, it beats the transformer used alone.
- **I removed a shortcut the model learned.** QASPER's question writers had read the abstract, so
  they never asked about it, and the ranker learned to avoid abstracts. That raised the score by
  about 2 points in cross-validation but is wrong for real readers, so abstracts are left out of
  training. "What is this paper about?" has its own simple rule instead.
- **No overlap between passages.** Overlap is common advice, but it lowered the score here, because
  repeated text uses up room.
- **No confident "not in this paper".** I tried to detect unanswerable questions from the search
  scores. It was barely better than guessing (AUC 0.57), so the app only points out when most of
  the question's key words are missing from the text.

## What changed since the first version

The [first version](https://github.com/JAGHDHEEP/Research-Buddy/tree/ecf2ee87fce6de20c565100ff68fa3867531fc35)
was a Streamlit form around LangChain and OpenAI.

| | First version | Now |
| --- | --- | --- |
| Works today? | No. It calls `text-davinci-003`, which OpenAI shut down in January 2024 | Yes, without a key |
| API calls for a 12-page paper | 74 to load it, then 150 more per question, because every click embedded the whole paper again | 0 for search, 1 per question with AI answers on |
| Sources | Always lists all five retrieved chunks | The exact sentences, highlighted on the page |
| Checking the AI | None | Every quote and number is looked up in the paper |
| Dependencies | 98 pinned packages that no longer install on current Python | 4 packages, tested on Python 3.10 and 3.14 |
| Tests | None | 47 tests, run on every change |
| Papers at once | One | Several |

I removed the "email me the answer" box. Anyone could use it to send email to any address from the
app's account. There is a download button instead.

## Limits

- It reads text, not images. Scanned papers need OCR first, and numbers in charts and large tables
  are skipped.
- The quote check proves that the words are in the paper. It cannot prove that the model understood
  them, so read the highlighted sentence.
- The ranker was trained on papers about language technology. Other fields should work, but I have
  not measured them.
- I tested the AI answer mode with simulated replies, and have not scored a real model's answers.

## Run it yourself

```bash
pip install -r requirements.txt
streamlit run main.py
```

Tests and evaluation:

```bash
pip install -r requirements-dev.txt
pytest
python -m eval.run     # the table above, except the transformer row (downloads 15 MB)
python -m eval.train   # retrain the ranker
```

The hosted version needs no build step. [`index.html`](index.html) loads the same Python files with
[stlite](https://github.com/whitphx/stlite), so GitHub Pages can serve this repository as it is.

## Credits

Code: [MIT](LICENSE). Embeddings:
[potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) (MIT), stored here with 8-bit
numbers. Data: [QASPER](https://allenai.org/data/qasper), Dasigi et al., 2021 (CC BY 4.0). Sample
paper: [BERT](https://aclanthology.org/N19-1423/), Devlin et al., 2019 (CC BY 4.0).

Related experiments: [research-buddy-nextgen](https://github.com/JAGHDHEEP/research-buddy-nextgen)
and [research-buddy-evidence-desk](https://github.com/JAGHDHEEP/research-buddy-evidence-desk).
