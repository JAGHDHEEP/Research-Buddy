"""Research Buddy's screen. Run it with: streamlit run main.py"""

from __future__ import annotations

import html
import re
from pathlib import Path

import streamlit as st

from research_buddy.answer import (
    MODEL_CHARS,
    PROVIDERS,
    Claim,
    ModelError,
    Provider,
    ask_model,
    to_markdown,
)
from research_buddy.document import SUPPORTED, Paper, UnreadableFile, load
from research_buddy.embed import Embedder
from research_buddy.headings import is_searchable
from research_buddy.search import Hit, Index, Quote, best_quotes
from research_buddy.view import page_image

REPO = "https://github.com/JAGHDHEEP/research-buddy-v2"
SAMPLE = Path(__file__).parent / "sample" / "bert.pdf"
SAMPLE_NAME = "BERT (sample paper).pdf"
SAMPLE_QUESTIONS = [
    "Which corpus was used for pre-training?",
    "What does this paper propose?",
    "What learning rates were tried for fine-tuning?",
    "How is BERT different from ELMo?",
]
ANY_PAPER_QUESTIONS = [
    "What does this paper propose?",
    "Which datasets were used?",
    "What are the limitations?",
]
CONTEXT_CHARS = 500  # shown around a quote from a Word or text file

STYLE = """
<style>
.block-container { padding-top: 3.2rem; max-width: 1280px; }
h1 { letter-spacing: -0.02em; padding-bottom: 0 !important; }
.stMain h2 { font-size: 1.75rem; }
[data-testid="stCaptionContainer"] { opacity: 1; color: #5c5650; }
.rb-quote { font-size: 1.02rem; line-height: 1.55; margin: 0 0 .5rem; overflow-wrap: anywhere; }
.rb-quote mark { background: #ffe27a; color: #1f1a17; padding: .08em .15em;
  border-radius: 3px; box-decoration-break: clone; -webkit-box-decoration-break: clone; }
.rb-where { font-size: .85rem; color: #5c5650; margin: 0; overflow-wrap: anywhere; }
.rb-claim { font-size: 1.08rem; line-height: 1.5; margin: 0 0 .15rem; }
.rb-ok, .rb-bad { font-size: .85rem; margin: 0; overflow-wrap: anywhere; }
.rb-ok { color: #17703a; } .rb-bad { color: #b3261e; font-weight: 600; }
</style>
"""

Place = tuple[str, int]  # paper name, page number


@st.cache_resource(show_spinner=False)
def embedder() -> Embedder:
    return Embedder()


def main() -> None:
    st.set_page_config("Research Buddy", "📖", layout="wide")
    st.html(STYLE)
    st.session_state.setdefault("question", SAMPLE_QUESTIONS[0])

    with st.sidebar:
        files = choose_files()
        provider, key, model = choose_model()
        st.caption(f"[How it works and test results]({REPO}#readme)")

    index = build_index(files)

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
        st.error(as_text(problem))
    if not index.passages:
        st.info("Add a readable paper in the sidebar to start.")
        return

    question, compare = ask_box(index, ANY_PAPER_QUESTIONS if files else SAMPLE_QUESTIONS)
    if not question:
        st.info("Type a question to search the paper.")
        return

    if compare:
        quotes = [
            quote
            for name in index.papers
            for quote in best_quotes(index.search(question, paper=name), count=1)
        ]
    else:
        quotes = best_quotes(index.search(question))

    left, right = st.columns([5, 6], gap="large")
    with left:
        claims = model_answer(question, compare, index, provider, key, model) if key else []
        # Quotes behind the model's answer come first: they decide which page opens.
        evidence = [claim.quote for claim in claims if claim.quote] + quotes
        shown = current_page(evidence, index)
        show_claims(claims, shown, index)
        show_quotes(question, index, quotes, shown)
        if evidence:
            st.download_button(
                "Download as Markdown",
                to_markdown(question, claims, quotes),
                file_name="research-buddy-answer.md",
                mime="text/markdown",
            )
    with right:
        show_paper(index, evidence, shown)


def choose_files() -> list:
    st.header("Your papers")
    files = st.file_uploader(
        "Add PDF, Word or text files",
        type=list(SUPPORTED),
        accept_multiple_files=True,
        help="Scanned pages have no text to search, so run those through an OCR tool first.",
    )
    return files or []


def choose_model() -> tuple[Provider, str, str]:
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
    return provider, key.strip(), model


def build_index(files: list) -> Index:
    """Read and index the papers once, not on every click."""
    state = st.session_state
    wanted = tuple(file.file_id for file in files)
    if state.get("indexed") == wanted:
        return state.index
    papers: list[Paper] = []
    problems = []
    already_read = state.get("read", {})
    with st.spinner("Reading the paper..." if len(files) < 2 else "Reading the papers..."):
        if not files:
            papers.append(load(SAMPLE_NAME, SAMPLE.read_bytes()))
        for file in files:
            try:
                paper = already_read.get(file.file_id) or load(file.name, file.getvalue())
            except UnreadableFile as error:
                problems.append(str(error))
                continue
            already_read[file.file_id] = paper
            paper.name = unique_name(file.name, {p.name for p in papers})
            papers.append(paper)
        state.index = Index(papers, embedder())
    read = {file_id: paper for file_id, paper in already_read.items() if file_id in wanted}
    if files and state.question in SAMPLE_QUESTIONS:  # those are about the sample
        state.question = ANY_PAPER_QUESTIONS[0]
    state.update(read=read, problems=problems, indexed=wanted)
    state.pop("page", None)
    return state.index


def unique_name(name: str, taken: set[str]) -> str:
    """Two different files can have the same name."""
    path, number, unique = Path(name), 2, name
    while unique in taken:
        unique = f"{path.stem} ({number}){path.suffix}"
        number += 1
    return unique


def ask_box(index: Index, examples: list[str]) -> tuple[str, bool]:
    def start_again(example: str = "") -> None:
        st.session_state.pop("page", None)
        if example:
            st.session_state.question = example

    with st.form("ask", border=False):
        box, button = st.columns([6, 1], vertical_alignment="bottom")
        box.text_input("Your question", key="question")
        button.form_submit_button("Ask", type="primary", width="stretch", on_click=start_again)
    with st.container(horizontal=True, gap="small"):
        for example in examples:
            st.button(example, on_click=start_again, args=(example,))
    compare = len(index.papers) > 1 and st.toggle(
        "Compare: show the best sentence from each paper", on_change=start_again
    )
    return st.session_state.question.strip(), compare


def model_answer(
    question: str, compare: bool, index: Index, provider: Provider, key: str, model: str
) -> list[Claim]:
    """Ask once per question. Later clicks reuse the reply, or the error, without paying again."""
    state = st.session_state
    st.header("Answer")
    asked = (question, compare, state.indexed, provider.name, model, key)
    if state.get("asked") != asked:
        state.update(asked=asked, claims=[], model_error="")
        try:
            with st.spinner(f"Asking {provider.name}..."):
                hits = hits_for_model(question, compare, index)
                state.claims = ask_model(question, hits, index.papers, provider, key, model)
        except ModelError as error:
            state.model_error = str(error)
    if state.model_error:
        st.error(as_text(state.model_error))
        st.button("Try again", on_click=lambda: state.pop("asked", None))
    elif not state.claims:
        st.info("The model did not find an answer in the passages it was given.")
    return state.claims


def hits_for_model(question: str, compare: bool, index: Index) -> list[Hit]:
    if not compare:
        return index.search(question, MODEL_CHARS)
    share = MODEL_CHARS // len(index.papers)
    return [hit for name in index.papers for hit in index.search(question, share, paper=name)]


def show_claims(claims: list[Claim], shown: Place, index: Index) -> None:
    for number, claim in enumerate(claims):
        with st.container(gap="small"):
            st.html(f'<p class="rb-claim">{html.escape(claim.text)}</p>')
            if claim.problem:
                st.html(f'<p class="rb-bad">Not verified. {html.escape(claim.problem)}</p>')
            else:
                where = html.escape(describe(claim.quote, index))
                st.html(f'<p class="rb-ok">Quote found. {where}</p>')
            page_button(claim.quote, shown, f"claim-{number}")


def show_quotes(question: str, index: Index, quotes: list[Quote], shown: Place) -> None:
    st.header("Best matches in the paper" if len(index.papers) == 1 else "Best matches")
    if missing := index.missing_words(question):
        st.warning(
            f"Not found in the text: {as_text(', '.join(missing))}. "
            "The paper may not answer this question."
        )
    if not quotes:
        st.info("No full sentences to show. Try other words.")
        return
    for number, quote in enumerate(quotes):
        with st.container(border=True):
            st.html(
                f'<p class="rb-quote">{html.escape(quote.full_text)}</p>'
                f'<p class="rb-where">{html.escape(describe(quote, index))}</p>'
            )
            page_button(quote, shown, f"quote-{number}")
    st.caption(
        "Copied word for word from the paper. If the paper does not answer your question, "
        "these are only the closest text."
    )


def as_text(message: str) -> str:
    """Show a file name or an error as it is, not as Markdown."""
    return re.sub(r"([\\`*_\[\]<>$:~#|!])", r"\\\1", message)


def describe(quote: Quote, index: Index) -> str:
    paper = [quote.paper] if len(index.papers) > 1 else []
    return ". ".join(paper + ([quote.place] if quote.place else []))


def page_button(quote: Quote | None, shown: Place, key: str) -> None:
    if quote and (quote.paper, quote.page) != shown:
        label = f"Show page {quote.page}" if quote.page else "Show in context"
        st.button(label, key=key, on_click=go_to, args=((quote.paper, quote.page),))


def go_to(place: Place) -> None:
    st.session_state.page = place


def current_page(evidence: list[Quote], index: Index) -> Place:
    """The page on screen: the one the reader picked, or else the one with the first quote."""
    if picked := st.session_state.get("page"):
        return picked
    if evidence:
        return evidence[0].paper, evidence[0].page
    first = next(iter(index.papers.values()))
    return first.name, first.pages[0].number


def show_paper(index: Index, evidence: list[Quote], shown: Place) -> None:
    paper = index.papers[shown[0]]
    here = [quote for quote in evidence if (quote.paper, quote.page) == shown]
    if len(index.papers) > 1:
        st.html(f'<p class="rb-where">{html.escape(paper.name)}</p>')
    if not paper.pdf:
        st.header("In context")
        for quote in here:
            st.html(f'<p class="rb-quote">{in_context(quote)}</p>')
        return
    number, last = shown[1], len(paper.pages)
    title, back, forward = st.columns([6, 1, 1], vertical_alignment="center")
    title.header(f"Page {number} of {last}")
    back.button(
        "‹", help="Previous page", disabled=number == 1, width="stretch",
        on_click=go_to, args=((paper.name, number - 1),),
    )  # fmt: skip
    forward.button(
        "›", help="Next page", disabled=number == last, width="stretch",
        on_click=go_to, args=((paper.name, number + 1),),
    )  # fmt: skip
    contents, switch = st.columns([3, 2], vertical_alignment="bottom")
    with contents:
        choose_section(paper)
    whole = switch.toggle("Whole page", value=False) if here else True
    spans = tuple((quote.start, quote.end) for quote in here)
    image = draw_page(paper, number, here, (st.session_state.indexed, *shown, spans, whole), whole)
    if image:
        marked = " The quoted sentences are highlighted." if here else ""
        st.image(image, width="stretch", alt=f"Page {number} of {paper.name}.{marked}")
    else:
        st.warning("This page is damaged, so it cannot be shown.")


def choose_section(paper: Paper) -> None:
    sections = {
        f"p. {page.number}  {section.title}": page.number
        for page in paper.pages
        for section in page.sections
        if section.start or section.body or page.number == 1  # else it began on an earlier page
        if section.title and (is_searchable(section.title) or section.body)
    }

    def jump() -> None:
        if picked := st.session_state.section:
            go_to((paper.name, sections[picked]))
            st.session_state.section = None

    if sections:
        st.selectbox(
            "Contents", list(sections), index=None, key="section", on_change=jump,
            placeholder="Go to a section", label_visibility="collapsed",
        )  # fmt: skip


@st.cache_data(max_entries=10, show_spinner=False)
def draw_page(_paper: Paper, number: int, _quotes: list[Quote], cache_key: tuple, whole: bool):
    return page_image(_paper, number, _quotes, whole=whole)


def in_context(quote: Quote) -> str:
    """The quote as HTML, highlighted, with some of the text around it."""
    text = quote.page_text
    start = max(0, quote.start - CONTEXT_CHARS)
    end = min(len(text), quote.end + CONTEXT_CHARS)
    before = text[start : quote.start]
    after = text[quote.end : end]
    if start:
        before = "… " + before.split(" ", 1)[-1]
    if end < len(text):
        after = after.rsplit(" ", 1)[0] + " …"
    marked = f"<mark>{html.escape(quote.text)}</mark>"
    return (html.escape(before) + marked + html.escape(after)).replace("\n", "<br>")


main()
