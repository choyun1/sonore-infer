"""Display math (``$$ ... $$`` or ``\\[ ... \\]``) inside list items.

pymdownx.arithmatex finds a display-math block only when ``$$`` is the first
character of the block. Inside a numbered list item the Markdown is indented
by three spaces (the width of ``1. ``, which GitHub needs), while
mdx_truly_sane_lists removes only two, so one space is left before ``$$``,
arithmatex does not see the block, and the formula reaches the page as plain
text with its backslash escapes eaten. This extension adds a block processor
that accepts the same blocks with leading spaces and writes the same HTML as
arithmatex (``<div class="arithmatex">\\[ ... \\]</div>``), which MathJax then
typesets. Listed in website/mkdocs.yml after pymdownx.arithmatex.
"""

from __future__ import annotations

from markdown import Extension
from pymdownx.arithmatex import RE_BRACKET_BLOCK, RE_DOLLAR_BLOCK, BlockArithmatexProcessor


class IndentedMathExtension(Extension):
    def extendMarkdown(self, md):  # noqa: N802 (Markdown's name)
        pattern = rf"(?s)^[ ]+(?:{RE_DOLLAR_BLOCK}|{RE_BRACKET_BLOCK})[ ]*$"
        processor = BlockArithmatexProcessor(pattern, {"generic": True}, md)
        # just above arithmatex's own block processor (79.9)
        md.parser.blockprocessors.register(processor, "indented-math-block", 80)


def makeExtension(**kwargs):  # noqa: N802 (Markdown's name)
    return IndentedMathExtension(**kwargs)
