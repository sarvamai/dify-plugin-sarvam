"""Guard the Marketplace README against Dify's renderer quirks.

The Marketplace renders README.md with Dify's Streamdown wrapper. Two
behaviours there are not visible in the plugin package itself:

* ``preprocessThinkTag`` rewrites every literal ``<think>`` / ``</think>``
  into a collapsed ``<details data-think>`` block before Markdown parsing.
  It does not skip inline code, so a backticked ``<think>`` still swallows
  the rest of the page.
* ``renderSoftBreaks`` is on by default, so every source newline becomes a
  ``<br>``. Paragraphs must therefore be one line each.

These tests mirror those two behaviours without needing the Dify web app.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "PRIVACY.md"]

THINK_OPEN_RE = re.compile(r"(<think>\s*)+", re.IGNORECASE)
THINK_CLOSE_RE = re.compile(r"(\s*</think>)+", re.IGNORECASE)
LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s")
SKIP_BLOCK_RE = re.compile(r"^\s*(?:```|---)")
# Headings, table rows and quote lines render on their own lines, so a newline after them is fine.
STANDALONE_LINE_RE = re.compile(r"^\s*(?:#|\||>)")


def preprocess_think_tag(content: str) -> str:
    """Mirror Dify's preprocessThinkTag for the tags that break the page."""
    content = THINK_OPEN_RE.sub("<details data-think=true>\n", content)
    return THINK_CLOSE_RE.sub("\n[ENDTHINKFLAG]</details>", content)


def hard_wrapped_lines(content: str) -> list[str]:
    """Return lines that the Marketplace would render as stray <br> breaks."""
    problems: list[str] = []
    for block in re.split(r"\n\s*\n", content):
        lines = block.splitlines()
        if not lines or SKIP_BLOCK_RE.match(lines[0]):
            continue
        # Check the text that follows a heading, table or quote with no blank line between.
        while lines and STANDALONE_LINE_RE.match(lines[0]):
            lines = lines[1:]
        if not lines:
            continue
        if LIST_ITEM_RE.match(lines[0]):
            for line in lines[1:]:
                if line.strip() and not LIST_ITEM_RE.match(line):
                    problems.append(line)
            continue
        if len(lines) > 1:
            problems.extend(lines[1:])
    return problems


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("## H\nline one\nline two", ["line two"]),
        ("| a |\n| --- |\n| b |\nline one\nline two", ["line two"]),
        ("> quote\n> more\nline one\nline two", ["line two"]),
        ("## H\n- item\nwrapped", ["wrapped"]),
        ("## H\nsingle line", []),
        ("| a |\n| --- |\n| b |", []),
    ],
)
def test_hard_wrapped_lines_checks_text_after_standalone_lines(
    content: str, expected: list[str]
) -> None:
    assert hard_wrapped_lines(content) == expected


@pytest.mark.parametrize("path", DOCS, ids=lambda path: path.name)
def test_docs_do_not_trigger_think_blocks(path: Path) -> None:
    rendered = preprocess_think_tag(path.read_text())
    assert "<details data-think" not in rendered
    assert "[ENDTHINKFLAG]" not in rendered


@pytest.mark.parametrize("path", DOCS, ids=lambda path: path.name)
def test_docs_do_not_hard_wrap_paragraphs(path: Path) -> None:
    problems = hard_wrapped_lines(path.read_text())
    assert not problems, f"{path.name} has hard-wrapped lines: {problems}"
