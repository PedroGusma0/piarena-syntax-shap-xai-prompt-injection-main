"""Feature grouping for Kernel SHAP: which *players* the coalition game has.

By default `ClassifierKernelExplainer` makes every WORD a player (`group_by="word"`, the
original behavior, untouched). This module supplies the alternative groupings, where a player is
a run of consecutive words:

* `"sentence"` — one player per sentence (split at `.`/`!`/`?` followed by whitespace and an
  upper-case letter or digit — the same rule `scripts/xai_relatorio_v2.py` uses for its
  injection-point plots, so both agree on what a "sentence" is).
* `"chunk"`    — consecutive blocks of approximately `group_size` characters (or words, with
  `group_unit="words"`), cut at word boundaries and never at punctuation. Independent of the
  text's punctuation, so it works for text with no periods, URLs, abbreviations, code, etc.

Everything here is pure Python (no torch/transformers) so it can be unit-tested and imported cheaply.
A grouping is expressed as a list of `(start, end)` character spans over the explained text, in
order; `assign_words` then maps each word feature to the span its first character falls in.
"""
import re
from typing import List, Sequence, Tuple

GROUP_BY = ("word", "sentence", "chunk")
GROUP_UNITS = ("chars", "words")

# Same boundary as scripts/xai_relatorio_v2.py::_SENT_END.
_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9])")

Span = Tuple[int, int]


def _strip_span(text: str, a: int, b: int):
    seg = text[a:b]
    a2 = a + len(seg) - len(seg.lstrip())
    b2 = b - (len(seg) - len(seg.rstrip()))
    return (a2, b2) if b2 > a2 else None


def sentence_spans(text: str) -> List[Span]:
    """`(start, end)` character span of each sentence, without the edge whitespace."""
    cuts, a = [], 0
    for m in _SENT_END.finditer(text):
        cuts.append((a, m.start()))
        a = m.end()
    cuts.append((a, len(text)))
    return [s for s in (_strip_span(text, a, b) for a, b in cuts) if s]


def chunk_spans(text: str, size: int, unit: str = "chars") -> List[Span]:
    """Consecutive blocks of approximately `size` `unit`s ("chars" | "words"), cut between words.

    Greedy: a block takes words while it stays within `size` (always at least one word), so blocks
    are <= `size` except when a single word is longer. A short trailing block (< size/3) is merged
    into the previous one so the last player is not a fragment."""
    if unit not in GROUP_UNITS:
        raise ValueError(f"group_unit must be one of {GROUP_UNITS}, got {unit!r}")
    if size is None or size < 1:
        raise ValueError(f"group_size must be a positive int for group_by='chunk', got {size!r}")
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    spans: List[Span] = []
    cur_a = cur_b = None
    cur_n = 0
    for a, b in words:
        if cur_a is None:
            cur_a, cur_b, cur_n = a, b, 1
            continue
        extra = (b - cur_a) if unit == "chars" else (cur_n + 1)
        if extra <= size:
            cur_b, cur_n = b, cur_n + 1
        else:
            spans.append((cur_a, cur_b))
            cur_a, cur_b, cur_n = a, b, 1
    if cur_a is not None:
        last_len = (cur_b - cur_a) if unit == "chars" else cur_n
        if spans and last_len < size / 3:
            spans[-1] = (spans[-1][0], cur_b)
        else:
            spans.append((cur_a, cur_b))
    return spans


def group_spans(text: str, group_by: str, group_size=None, group_unit: str = "chars") -> List[Span]:
    if group_by == "sentence":
        return sentence_spans(text)
    if group_by == "chunk":
        return chunk_spans(text, group_size, group_unit)
    raise ValueError(f"group_by must be one of {GROUP_BY[1:]} here, got {group_by!r}")


def assign_words(word_starts: Sequence[int], spans: Sequence[Span]) -> List[int]:
    """Group index of each word, by the span its first character falls in. A word outside every
    span (cannot happen for spans built from the same text, kept for safety) joins the nearest
    preceding span. Indices are 0..len(spans)-1 and non-decreasing for ordered input."""
    out, j = [], 0
    for s in word_starts:
        while j + 1 < len(spans) and s >= spans[j + 1][0]:
            j += 1
        out.append(j)
    return out
