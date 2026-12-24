"""Research Buddy's screen. Run it with: streamlit run main.py"""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from research_buddy.answer import PROVIDERS, Claim, ModelError, ask_model, to_markdown
from research_buddy.document import SUPPORTED, Paper, UnreadableFile, load
from research_buddy.embed import Embedder
from research_buddy.search import Hit, Index, Quote, best_quotes
from research_buddy.view import page_image

REPO = "https://github.com/JAGHDHEEP/Research-Buddy"
SAMPLE = Path(__file__).parent / "sample" / "bert.pdf"
SAMPLE_NAME = "BERT (sample paper).pdf"
SAMPLE_QUESTIONS = [
    "Which corpus was used for pre-training?",
    "What does this paper propose?",
    "What learning rates were tried for fine-tuning?",
    "How is BERT different from ELMo?",
]

STYLE = """
<style>
.block-container { padding-top: 3.2rem; max-width: 1280px; }
h1 { letter-spacing: -0.02em; padding-bottom: 0 !important; }
.rb-quote { font-size: 1.02rem; line-height: 1.55; margin: 0 0 .5rem; overflow-wrap: anywhere; }
.rb-quote mark { background: #ffe27a; color: #1f1a17; padding: .08em .15em;
  border-radius: 3px; box-decoration-break: clone; -webkit-box-decoration-break: clone; }
.rb-where { font-size: .85rem; opacity: .75; margin: 0; }
.rb-claim { font-size: 1.08rem; line-height: 1.5; margin: 0 0 .15rem; }
.rb-ok, .rb-bad { font-size: .85rem; margin: 0 0 .9rem; }
.rb-ok { color: #17703a; } .rb-bad { color: #b3261e; font-weight: 600; }
</style>
"""


@st.cache_resource(show_spinner=False)
def embedder() -> Embedder:
    return Embedder()


def main() -> None:
    st.set_page_config("Research Buddy", "📖", layout="wide")
    st.html(STYLE)
    state = st.session_state
    state.setdefault("question", SAMPLE_QUESTIONS[0])

    with st.sidebar:
        files = choose_files()
        provider, key, model = choose_model()
        st.caption(f"[How it works and test results]({REPO}#readme)")

    index, papers = build_index(files)

    st.title("Research Buddy")
    if files:
        st.markdown("Ask your papers a question. Get the exact sentences, on the exact page.")
    else:
        st.markdown(
            "Ask a paper a question. Get the exact sentences, on the exact page.  \n"
            "Now reading a sample: **BERT** (Devlin et al., 2019). "
            "Add your own paper in the sidebar."
        )
    for problem in st.session_state.problems:
        st.error(problem)
    if not index.passages:
        st.info("Add a readable paper in the sidebar to start.")
        return

    question = ask_box(show_examples=not files)
    if not question:
        st.info("Type a question to search the paper.")
        return

    hits = index.search(question)
    quotes = best_quotes(hits)
    claims = model_answer(question, hits, provider, key, model) if key else None

    # Quotes behind the model's answer come first: they decide which page opens.
    evidence = [claim.quote for claim in claims or [] if claim.quote] + quotes
    shown = current_page(evidence) if evidence else ("", 0)

    left, right = st.columns([5, 6], gap="large")
    with left:
        if claims is not None:
            show_answer(claims)
        show_quotes(question, index, quotes, shown, papers)
        st.download_button(
            "Download as Markdown",
            to_markdown(question, claims or [], quotes),
            file_name="research-buddy-answer.md",
            mime="text/markdown",
        )
    with right:
        if evidence:
            show_page(papers, evidence, shown)


def choose_files() -> list:
    st.header("Your papers")
    files = st.file_uploader(
        "Add PDF, Word or text files",
        type=list(SUPPORTED),
        accept_multiple_files=True,
        help="Scanned pages have no text to search, so run those through an OCR tool first.",
    )
    return files or []


def choose_model() -> tuple:
    st.header("AI answers (optional)")
    st.caption(
        "Search works without a key. With one, a language model also writes an answer, and "
        "every quote it gives is checked against the paper."
    )
    name = st.selectbox("Service", [p.name for p in PROVIDERS])
    provider = next(p for p in PROVIDERS if p.name == name)
    key = st.text_input("API key", type="password", help="Kept only until you close this tab.")
    model = st.text_input("Model", value=provider.model, key=f"model-{provider.name}")
    st.caption(f"[Get a key from {provider.name}]({provider.key_page})")
    return provider, key, model


def build_index(files: list) -> tuple[Index, dict[str, Paper]]:
    """Read and index the papers once, not on every click."""
    state = st.session_state
    wanted = tuple((f.name, f.file_id) for f in files)
    if state.get("indexed") != wanted:
        papers: dict[str, Paper] = {}
        problems = []
        with st.spinner("Reading the paper..."):
            if files:
                for file in files:
                    name = file.name
                    if name in papers:  # two different files with the same name
                        name = f"({len(papers) + 1}) {name}"
                    try:
                        papers[name] = load(name, file.getvalue())
                    except UnreadableFile as error:
                        problems.append(str(error))
            else:
                papers[SAMPLE_NAME] = load(SAMPLE_NAME, SAMPLE.read_bytes())
            state.index = Index(list(papers.values()), embedder())
        state.update(papers=papers, problems=problems, indexed=wanted)
        state.pop("page", None)
    return state.index, state.papers


def ask_box(show_examples: bool) -> str:
    def use(example: str) -> None:
        st.session_state.question = example
        st.session_state.pop("page", None)

    with st.form("ask", border=False):
        box, button = st.columns([6, 1], vertical_alignment="bottom")
        box.text_input("Your question", key="question")
        if button.form_submit_button("Ask", type="primary", width="stretch"):
            st.session_state.pop("page", None)
    if show_examples:
        with st.container(horizontal=True, gap="small"):
            for example in SAMPLE_QUESTIONS:
                st.button(example, on_click=use, args=(example,))
    return st.session_state.question.strip()


def model_answer(
    question: str, hits: list[Hit], provider, key: str, model: str
) -> list[Claim] | None:
    """Ask once per question. Later clicks reuse the answer instead of paying for it again."""
    state = st.session_state
    asked = (question, state.indexed, provider.name, model)
    if state.get("asked") != asked:
        try:
            with st.spinner(f"Asking {provider.name}..."):
                state.claims = ask_model(question, hits, provider, key, model)
        except ModelError as error:
            st.error(str(error))
            return None
        state.asked = asked
    return state.claims


def show_answer(claims: list[Claim]) -> None:
    st.subheader("Answer")
    if not claims:
        st.info("The model did not find an answer in the passages it was given.")
        return
    for claim in claims:
        if claim.problem:
            check = f'<p class="rb-bad">Not verified. {html.escape(claim.problem)}</p>'
        else:
            check = f'<p class="rb-ok">Quote found on page {claim.quote.passage.page}</p>'
        st.html(f'<p class="rb-claim">{html.escape(claim.text)}</p>{check}')


def current_page(quotes: list[Quote]) -> tuple[str, int]:
    """The page on screen: the one the reader picked, or the one with the first quote."""
    first = quotes[0].passage
    return st.session_state.get("page") or (first.paper, first.page)


def show_quotes(
    question: str,
    index: Index,
    quotes: list[Quote],
    shown: tuple[str, int],
    papers: dict[str, Paper],
) -> None:
    st.subheader("Best matches in the paper")
    if missing := index.missing_words(question):
        st.warning(
            f"Not found in the text: {', '.join(missing)}. The paper may not answer this question."
        )
    for number, quote in enumerate(quotes):
        passage = quote.passage
        where = f"Page {passage.page}" + (f", {passage.section}" if passage.section else "")
        if len(papers) > 1:
            where = f"{passage.paper}. {where}"
        with st.container(border=True):
            st.html(
                f'<p class="rb-quote">{html.escape(quote.text)}</p>'
                f'<p class="rb-where">{html.escape(where)}</p>'
            )
            here = (passage.paper, passage.page)
            if here != shown and st.button(f"Show page {passage.page}", key=f"show-{number}"):
                st.session_state.page = here
                st.rerun()
    st.caption(
        "Copied word for word from the paper. If the paper does not answer your question, "
        "these are only the closest text."
    )


def show_page(papers: dict[str, Paper], quotes: list[Quote], shown: tuple[str, int]) -> None:
    name, number = shown
    paper = papers[name]
    here = [q for q in quotes if (q.passage.paper, q.passage.page) == shown]
    if paper.pdf:
        title, switch = st.columns([3, 2], vertical_alignment="center")
        title.subheader(f"Page {number} of {len(paper.pages)}")
        whole = switch.toggle("Whole page", value=False)
        st.image(page_image(paper, number, here, whole=whole), width="stretch")
    else:
        st.subheader("In context")
        for passage in {q.passage: None for q in here}:
            st.html(f'<p class="rb-quote">{mark(passage, here)}</p>')


def mark(passage, quotes: list[Quote]) -> str:
    """The passage as HTML, with its quotes highlighted."""
    out, at = [], passage.start
    for quote in sorted((q for q in quotes if q.passage == passage), key=lambda q: q.start):
        if quote.start < at:
            continue
        out.append(html.escape(passage.page_text[at : quote.start]))
        out.append(f"<mark>{html.escape(quote.text)}</mark>")
        at = quote.end
    out.append(html.escape(passage.page_text[at : passage.end]))
    return "".join(out).replace("\n", "<br>")


main()
