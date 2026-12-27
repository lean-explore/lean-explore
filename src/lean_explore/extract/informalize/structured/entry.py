"""Read a structured description from an answer, and write it as Markdown.

The stored form is plain Markdown, which reads well wherever a description
is shown, and which a reader that knows it can take apart again::

    **Title.** The statement.

    **Notation**

    - $X$: compact metric space

    **Hypotheses**

    - $X$ is connected.
"""

import re
from dataclasses import dataclass

NOTATION_HEADING = "**Notation**"
HYPOTHESES_HEADING = "**Hypotheses**"

_COMMON_WORDS = frozenset(
    "that with from this then where which have such let and for each every "
    "operatorname mathbb mathcal suppose function space real".split()
)
_SHARED_WORDS = 0.35
"""Share of an answer's words that the present description must also use."""


@dataclass(frozen=True)
class Notation:
    """What one symbol stands for."""

    label: str
    """The symbol as Markdown, with its dollar signs."""

    text: str


@dataclass(frozen=True)
class Hypothesis:
    """One assumption, with the rows of the sheet that it covers."""

    name: str
    rows: str
    text: str


@dataclass(frozen=True)
class Entry:
    """A description in parts, as a model answered it.

    Attributes:
        title: A few words naming the result.
        statement: The claim.
        notation: The symbols it uses.
        hypotheses: What it assumes beyond the notation.
        in_statement: Rows of the sheet that the statement says.
        in_notation: Rows of the sheet that the notation says.
        routine: Rows that need not be said.
        sheet: What the model wrote for each row before.
        kept: Whether the model found the present description good as it is.
    """

    title: str
    statement: str
    notation: tuple[Notation, ...] = ()
    hypotheses: tuple[Hypothesis, ...] = ()
    in_statement: str = ""
    in_notation: str = ""
    routine: str = ""
    sheet: str = ""
    kept: bool = False

    def as_answer(self) -> str:
        """Write the entry in the form a model is asked to answer in."""
        if self.kept:
            return "<keep/>"
        lines = [
            f"<title>{self.title}</title>",
            f"<statement>{self.statement}</statement>",
        ]
        for tag in ("in_statement", "in_notation", "routine"):
            if rows := getattr(self, tag):
                lines.append(f"<{tag}>{rows}</{tag}>")
        if self.notation:
            shown = [f"{each.label} :: {each.text}" for each in self.notation]
            lines += ["<notation>", *shown, "</notation>"]
        if self.hypotheses:
            shown = [f"{h.name} :: {h.rows} :: {h.text}" for h in self.hypotheses]
            lines += ["<hypotheses>", *shown, "</hypotheses>"]
        return "\n".join(lines)

    def as_text(self) -> str:
        """Write the entry for someone who checks it, without row numbers."""
        lines = [f"Title: {self.title}", f"Statement: {self.statement}"]
        lines += [f"Notation: {each.label} : {each.text}" for each in self.notation]
        lines += [f"Hypothesis: {each.text}" for each in self.hypotheses]
        return "\n".join(lines)

    def as_markdown(self) -> str:
        """Write the entry as it is stored."""
        title = _one_line(self.title).rstrip(".")
        parts = [f"**{title}.** {self.statement.strip()}"]
        if self.notation:
            lines = [f"- {n.label}: {_bare(n.text)}" for n in self.notation]
            parts += [NOTATION_HEADING, "\n".join(lines)]
        if self.hypotheses:
            lines = [f"- {_one_line(h.text)}" for h in self.hypotheses]
            parts += [HYPOTHESES_HEADING, "\n".join(lines)]
        return "\n\n".join(parts)


def is_structured(description: str) -> bool:
    """Whether a stored description already has one of the two lists."""
    headings = (NOTATION_HEADING, HYPOTHESES_HEADING)
    return any(f"\n\n{heading}\n\n- " in description for heading in headings)


def without_title(description: str) -> str:
    """Return a stored description without its bold title."""
    return re.sub(r"^\*\*[\s\S]+?\*\*\s*", "", description)


def word_count(text: str) -> int:
    """Count words, each formula as one."""
    return len(re.sub(r"\$\$?[^$]+\$\$?", " x ", text).split())


def _one_line(text: str) -> str:
    return re.sub(r"\s*\n\s*", " ", text).strip()


def _bare(text: str) -> str:
    """Leave out the final period of a text that is a single phrase."""
    text = _one_line(text)
    return text[:-1] if text.endswith(".") and ". " not in text else text


def _label(symbol: str) -> str:
    """Give a symbol the dollar signs that an answer may have left out."""
    symbol = re.sub(r"^\$|\$$", "", symbol).strip()
    if "$" not in symbol:
        return f"${symbol}$"
    # Words stand before the first formula, as in "countably $k$-rectifiable".
    in_words = symbol.split("$")[0].endswith(" ")
    if symbol.count("$") % 2:
        return f"{symbol}$" if in_words else f"${symbol}"
    return symbol if in_words or symbol.startswith("$") else f"${symbol}$"


def _tag(text: str, name: str) -> str:
    found = re.search(rf"<{name}>(.*?)</{name}>", text, re.S)
    return found[1].strip() if found else ""


def _join_formulas(text: str) -> str:
    """Join a formula on a line of its own to the line of the list it is in."""

    def joined(found: re.Match[str]) -> str:
        lines = re.sub(r"\n(?![^\n]*::)", " ", found[2].strip())
        return f"<{found[1]}>\n{lines}\n</{found[1]}>"

    return re.sub(r"<(notation|hypotheses)>(.*?)</\1>", joined, text, flags=re.S)


def _read_notation(lines: str) -> tuple[Notation, ...]:
    pairs = [line.split("::", 1) for line in lines.split("\n") if "::" in line]
    return tuple(
        Notation(_label(symbol.strip()), text.strip())
        for symbol, text in pairs
        if symbol.strip() and text.strip()
    )


def _read_hypothesis(line: str) -> Hypothesis:
    """Read ``name :: rows :: text``, of which the first two may be missing."""
    parts = [part.strip() for part in line.split("::")]
    if len(parts) == 1:
        return Hypothesis("", "", parts[0])
    if len(parts) > 2 and re.fullmatch(r"[\[\]AR\d,;\s\-–and]*", parts[1]):
        return Hypothesis(parts[0], parts[1], " ".join(parts[2:]))
    return Hypothesis(parts[0], "", " ".join(parts[1:]))


def _read_parts(text: str, sheet: str) -> Entry:
    text = _join_formulas(text)
    misplaced = re.search(
        r"<in_notation>((?:(?!</?(?:in_)?notation>)[\s\S])*?::[\s\S]*?)"
        r"</(?:in_)?notation>",
        text,
    )
    if misplaced and not _tag(text, "notation"):
        notation = f"<notation>\n{misplaced[1].strip()}\n</notation>"
        text = text.replace(misplaced[0], notation)
    lines = [line.strip() for line in _tag(text, "hypotheses").split("\n")]
    hypotheses = [_read_hypothesis(line) for line in lines if line]
    return Entry(
        title=_tag(text, "title"),
        statement=_tag(text, "statement"),
        notation=_read_notation(_tag(text, "notation")),
        hypotheses=tuple(each for each in hypotheses if each.text),
        in_statement=_tag(text, "in_statement"),
        in_notation=_tag(text, "in_notation"),
        routine=_tag(text, "routine"),
        sheet=sheet,
    )


def _telling_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", text.lower())) - _COMMON_WORDS


def _is_about(entry: Entry, description: str) -> bool:
    """Whether an answer shares enough words with the present description."""
    texts = [entry.title, entry.statement]
    texts += [each.text for each in entry.notation + entry.hypotheses]
    words = _telling_words(" ".join(texts))
    shared = words & _telling_words(description)
    return len(shared) >= _SHARED_WORDS * len(words)


def read_entry(answer: str, description: str) -> Entry | None:
    """Read the entry of an answer.

    Args:
        answer: What the model wrote.
        description: The present description.

    Returns:
        The entry, or None if the answer holds none or it is about something
        else than the present description.
    """
    sheet = _tag(answer, "sheet")
    text = re.sub(r"<sheet>.*?</sheet>", "", answer, flags=re.S)
    if "<entry" not in text:
        text = f"<entry 1>{text}</entry>"
    blocks = re.findall(
        r"<entry(?: 1)?>(.*?)(?=</entry|<entry(?: \d+)?>|\Z)", text, re.S
    )
    for block in reversed(blocks):
        if "<keep" in block:
            title = re.match(r"\*\*([\s\S]+?)\.?\*\*", description)
            return Entry(
                title=title[1] if title else "",
                statement=without_title(description),
                sheet=sheet,
                kept=True,
            )
        if "<statement>" in block:
            entry = _read_parts(block, sheet)
            if entry.statement and _is_about(entry, description):
                return entry
    return None
