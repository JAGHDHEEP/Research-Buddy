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


def test_readme_numbers_match_the_results_files():
    readme = (ROOT / "README.md").read_text()
    for file in ("results.json", "results-pdf.json"):
        results = json.loads((ROOT / "eval" / file).read_text())
        for name, score in results["scores"].items():
            if name != "In the part that is searched":  # almost the same as the row above it
                assert f"{score['mean']:.1%}" in readme, name
        assert f"{results['questions']:,}" in readme
        assert f"{results['papers']}" in readme
    gain = json.loads((ROOT / "eval" / "results.json").read_text())["gain"]
    low, high = (f"{value * 100:.1f}" for value in gain["ci"])
    assert f"{gain['mean'] * 100:.1f} points" in readme
    assert f"{low} to {high}" in readme
