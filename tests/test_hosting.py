"""Checks on the files that people see first: the hosted page and the README."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_index_html_lists_every_file_the_app_needs():
    block = re.search(r"const FILES = \[(.*?)\]", (ROOT / "index.html").read_text(), re.S)[1]
    listed = set(re.findall(r'"([^"]+)"', block))
    needed = {
        str(path.relative_to(ROOT).as_posix())
        for path in (ROOT / "research_buddy").rglob("*")
        if path.is_file() and path.suffix != ".pyc"
    }
    needed |= {"main.py", "sample/bert.pdf", ".streamlit/config.toml"}
    assert listed == needed
    assert all((ROOT / path).exists() for path in listed)
    assert (ROOT / ".nojekyll").exists()  # otherwise GitHub Pages hides .streamlit/


def test_readme_numbers_match_the_results_file():
    readme = (ROOT / "README.md").read_text()
    results = json.loads((ROOT / "eval" / "results.json").read_text())
    for name, score in results["scores"].items():
        assert f"{score['mean']:.1%}" in readme, name
    assert f"{results['gain']['mean'] * 100:.1f} points" in readme
    assert f"{results['questions']:,} questions" in readme
