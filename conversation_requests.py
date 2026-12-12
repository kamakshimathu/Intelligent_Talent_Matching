"""Deterministic command grammar and selection over the returned shortlist."""

import re
from dataclasses import dataclass
from typing import Literal

Intent = Literal["SEARCH", "REFINE_REQUIREMENTS", "COMPARE", "EXPLAIN_RANKING", "INTERVIEW_QUESTIONS", "EXIT"]
MAX_INTERVIEW_QUESTIONS = 7

_CARDINALS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
_ORDINALS = "zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split()
_NUMBERS = {word: value for words in (_CARDINALS, _ORDINALS) for value, word in enumerate(words)}
_NUMBERS.update({f"twenty {word}": value + 20 for words in (_CARDINALS, _ORDINALS)
                 for value, word in enumerate(words[1:10], start=1)})
_NUMBERS.update({"thirty": 30, "thirtieth": 30})
_QUANTITY = r"[+-]?[0-9]+(?:st|nd|rd|th)?|twenty[ -](?:[a-z]+)|[a-z]+"
_TOP = re.compile(rf"^(?:the\s+)?top(?:\s+({_QUANTITY}))?(?:\s+candidates?)?$", re.I)
_RANK = re.compile(rf"^(?:the\s+)?(?:(?:candidates?|rank(?:ed)?)\s+)?(?:number\s+|#\s*)?({_QUANTITY})(?:\s+candidate)?$", re.I)
_CHOICE_SEPARATOR = re.compile(r'"[^"]*"|(?P<separator>\s+(?:and|with|versus|vs\.?)\s+|\s*,\s*(?:and\s+)?)', re.I)
_POLITE = re.compile(r"^(?:(?:can|could|would) you\s+)?(?:please\s+)?", re.I)
_COMPARE = re.compile(r"^(?:compare\b|side by side\b|show\b(?=.*\bside by side\b))\s*", re.I)
_RANK_COMMAND = re.compile(r"^(?:why|explain)\b.*\b(?:rank(?:s|ed|ing)?|higher|above|first|second|third)\b", re.I)
_PAIR = re.compile(r"^(?:why (?:did|does|is|was)|explain why)\s+(.+?)\s+(?:(?:is|was|does|did)\s+)?(?:rank(?:s|ed)?\s+)?(?:higher than|ahead of|above)\s+(.+)$", re.I)
_REVIEW_COMMAND = re.compile(
    r"^(?:why (?:does|did|is|was)|explain why)\s+(.+?)\s+(?:requires?|needs?|in|flagged for)\s+(?:mandatory\s+)?evidence review$", re.I)
_RANK_TRAILER = re.compile(rf"\s+rank(?:s|ed)?(?:\s+(?:at|as))?\s+#?\s*({_QUANTITY})$", re.I)
_INTERVIEW = re.compile(
    rf"^(?:(?:generate|write|give(?: me)?|suggest|prepare|create|list)\s+)?(?:some\s+)?"
    rf"(?:(?!(?:interview|screening|technical)\b)({_QUANTITY})\s+)?"
    rf"(?:(?:interview|screening|technical)\s+)?questions?\b(.*)$", re.I)
_ASK_ABOUT = re.compile(r"^ask\s+(.+?)\s+about\b(.*)$", re.I)
_INTERVIEW_NOUN = re.compile(r"^(?:(?:generate|write|give(?: me)?|suggest|prepare|create|list)\b.*\bquestions?\b|(?:interview|screening)\s+questions?\b)", re.I)
_FOCUS = re.compile(r"\s+(?:focusing on|focused on|with a focus on|with emphasis on|about)\b\s*", re.I)
_PRIORITY = re.compile(r"\b(?:mandatory|required|must[- ]have|optional|nice[- ]to[- ]have|preferred)\b", re.I)
_REFINE = re.compile(r"^(?:actually\b|(?:refine|make|change|set|mark|add|remove|drop|keep|update)\s+)", re.I)
_DURATION_EDIT = re.compile(r"\b[0-9]+\+?\s*(?:months?|years?|mos?|yrs?)\b", re.I)


@dataclass(frozen=True)
class ConversationRequest:
    intent: Intent
    references: tuple[str, ...] = ()
    top_count: int | None = None
    comparative: bool = False
    question_count: int | None = None
    topics: str | None = None
    issue: str | None = None


class SelectionError(ValueError):
    """A safe message asking the user to correct a selection."""


def _number(text: str) -> int | None:
    key = " ".join(text.lower().replace("-", " ").split())
    if key in _NUMBERS:
        return _NUMBERS[key]
    match = re.fullmatch(r"([+-]?)([0-9]+)(?:st|nd|rd|th)?", text.lower())
    if match:
        digits = match[2].lstrip("0") or "0"
        value = int(digits) if len(digits) <= 3 else 1000
        return -value if match[1] == "-" else value
    return None


def _clean(text: str) -> str:
    return re.sub(r",?\s+please$", "", text.strip(" \t\r\n.?!"), flags=re.I)


def _selection(text: str) -> tuple[tuple[str, ...], int | None]:
    text = _clean(text)
    if not text or text.casefold() in {"candidates", "the candidates", "top candidates", "the top candidates"}:
        return (), None
    if match := _TOP.fullmatch(text):
        value = _number(match[1]) if match[1] else 1
        if value is not None:
            return (), value
    parts = []
    start = 0
    for match in _CHOICE_SEPARATOR.finditer(text):
        if match["separator"]:
            parts.append(text[start:match.start()].strip())
            start = match.end()
    parts.append(text[start:].strip())
    return tuple(parts), None


def _ranking(text: str) -> ConversationRequest:
    if match := _PAIR.fullmatch(text):
        return ConversationRequest("EXPLAIN_RANKING", tuple(match.groups()), comparative=True)
    if re.search(r"\b(?:higher|ahead|above|than|versus)\b", text, re.I):
        return ConversationRequest("EXPLAIN_RANKING", issue="Specify the two candidates whose ranks you want explained.")

    if match := re.fullmatch(r"(?:explain )?why (?:is |was |did |does )?(.+)", text, re.I):
        subject = match[1]
        trailer = _RANK_TRAILER.search(subject)
        if trailer and _number(trailer[1]) is not None:
            subject = subject[:trailer.start()]
        subject = re.sub(r"\s+(?:is|was|rank(?:s|ed)?)$", "", subject, flags=re.I)
    else:
        subject = re.sub(r"^explain\s+(?:the\s+)?", "", text, flags=re.I)
        subject = re.sub(r"(?:['’]s)?\s+ranking(?:\s+position)?$", "", subject, flags=re.I)
        subject = re.sub(r"^ranking\s+(?:of|for)\s+", "", subject, flags=re.I)
    if subject.casefold() in {"ranking", "ranks", "candidate ranking", "the ranking"}:
        return ConversationRequest("EXPLAIN_RANKING")
    references, top = _selection(subject)
    return ConversationRequest("EXPLAIN_RANKING", references, top_count=top,
                               issue=None if subject else "Specify the candidate whose rank you want explained.")


def _interview(count: str | None, trailing: str) -> ConversationRequest:
    number = _number(count.strip()) if count else None
    if count and (number is None or not 1 <= number <= MAX_INTERVIEW_QUESTIONS):
        return ConversationRequest("INTERVIEW_QUESTIONS", issue=f"Request between 1 and {MAX_INTERVIEW_QUESTIONS} interview questions.")
    candidate, *focus = _FOCUS.split(trailing, maxsplit=1)
    candidate = candidate.strip(" ,")
    topics = focus[0].strip(" ,") if focus else None
    if not candidate and topics and re.search(r"\bfor\b", topics, re.I):
        return ConversationRequest("INTERVIEW_QUESTIONS", issue="Put the candidate before the requested topic.")
    explicit = re.match(r"^for\b", candidate, re.I)
    if explicit:
        candidate = candidate[3:].strip()
        if not candidate:
            return ConversationRequest("INTERVIEW_QUESTIONS", issue="Specify a candidate for the interview questions.")
    elif candidate:
        return ConversationRequest("INTERVIEW_QUESTIONS", issue="Use 'interview questions for' followed by a candidate name or rank.")
    if focus and not topics:
        return ConversationRequest("INTERVIEW_QUESTIONS", issue="Specify the requested interview topic.")
    references, top = _selection(candidate)
    if explicit and not references and top is None:
        return ConversationRequest("INTERVIEW_QUESTIONS", issue="Choose one candidate for the interview questions.")
    return ConversationRequest("INTERVIEW_QUESTIONS", references, top, question_count=number, topics=topics)


def parse_request(query: str) -> ConversationRequest:
    text = _clean(_POLITE.sub("", (query or "").strip(), count=1))
    if text.casefold() in {"exit", "quit", "done", "accept"}:
        return ConversationRequest("EXIT")
    if match := _COMPARE.match(text):
        trailing = re.sub(r"\s+side by side$", "", text[match.end():], flags=re.I)
        references, top = _selection(trailing)
        return ConversationRequest("COMPARE", references, top)
    if match := _REVIEW_COMMAND.fullmatch(text):
        return ConversationRequest("EXPLAIN_RANKING", (match[1],))
    if _RANK_COMMAND.match(text):
        return _ranking(text)
    if (match := _ASK_ABOUT.fullmatch(text)) and match[1].casefold() not in {"candidates", "clients", "customers", "users"}:
        references, top = _selection(match[1])
        return ConversationRequest("INTERVIEW_QUESTIONS", references, top, topics=match[2].strip() or None,
                                   issue=None if match[2].strip() else "Specify the requested interview topic.")
    if match := _INTERVIEW.fullmatch(text):
        if match[1] is None or _number(match[1]) is not None or _INTERVIEW_NOUN.match(text):
            if match[1] is None and text.casefold().startswith("prepare ") and re.match(r"\s+and\b", match[2], re.I):
                return ConversationRequest("SEARCH")
            return _interview(match[1], match[2])
    if _INTERVIEW_NOUN.match(text):
        return ConversationRequest("INTERVIEW_QUESTIONS", issue="Specify an interview-question request, optionally with a candidate name or rank.")
    priority = _PRIORITY.search(text)
    edit = _REFINE.match(text)
    duration_edit = edit and _DURATION_EDIT.search(text) and re.search(r"\bexperience\b", text, re.I)
    priority_edit = priority and (edit or re.match(r"\s+(?:now|instead)\b", text[priority.end():], re.I))
    if (priority_edit or duration_edit) and not re.match(r"^(?:find|search|looking for)\b", text, re.I):
        if re.match(r"^(?:actually[ ,]+)?(?:make|mark|set|change)\s+(?:it|that|this|them)\b", text, re.I):
            return ConversationRequest("REFINE_REQUIREMENTS", issue="Which requirement should change?")
        return ConversationRequest("REFINE_REQUIREMENTS")
    return ConversationRequest("SEARCH")


def _resolve(reference: str, shortlist: list[dict]) -> dict:
    label = " ".join(reference.strip().strip('"').casefold().split())
    matches = [row for row in shortlist if row.get("candidate_id") == label]
    if not matches:
        names = [(" ".join(row.get("candidate_name", "").casefold().split()), row) for row in shortlist]
        matches = [row for name, row in names if label == name]
    if not matches:
        rank = _RANK.fullmatch(label)
        number = _number(rank[1]) if rank else None
        if number is not None:
            matches = [row for row in shortlist if row.get("rank") == number]
            if not matches:
                raise SelectionError("That rank is outside the current shortlist.")
        elif label and label not in {"top", "the top", "top candidate", "the top candidate"}:
            matches = [row for name, row in names if label in name]
        elif label:
            matches = shortlist[:1]
    if not matches:
        raise SelectionError("A requested candidate was not found in the current shortlist.")
    if len(matches) > 1:
        raise SelectionError("A candidate name is ambiguous. Use the displayed rank or stable candidate ID.")
    return matches[0]


def select_candidates(shortlist: list[dict], references: tuple[str, ...] = (), *,
                      top_count: int | None = None, default_count: int = 2) -> list[dict]:
    if not shortlist:
        raise SelectionError("Run a search first. The current shortlist has no candidates.")
    if top_count is not None:
        if not 1 <= top_count <= len(shortlist):
            raise SelectionError("The requested top count is outside the current shortlist.")
        return shortlist[:top_count]
    if not references:
        return shortlist[:default_count]
    selected = {}
    for reference in references:
        row = _resolve(reference, shortlist)
        selected.setdefault(row.get("candidate_id") or row.get("rank"), row)
    return list(selected.values())
