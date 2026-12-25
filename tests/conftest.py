from pathlib import Path

import pytest

from research_buddy.document import load
from research_buddy.embed import Embedder
from research_buddy.search import Index

SAMPLE = Path(__file__).parent.parent / "sample" / "bert.pdf"


@pytest.fixture(scope="session")
def embedder():
    return Embedder()


@pytest.fixture(scope="session")
def bert():
    return load("bert.pdf", SAMPLE.read_bytes())


@pytest.fixture(scope="session")
def index(bert, embedder):
    return Index([bert], embedder)
