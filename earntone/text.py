"""From a raw exhibit to the sentences a sentiment model should read, and what kind of exhibit it is.

Earnings releases mix narrative ("Revenue grew 12%, driven by cloud demand") with financial tables,
headings, legal text and an "About the company" paragraph. Table rows and legal text score close to
neutral and would pull every release's tone towards zero, so they are dropped:

- text from the first safe-harbor, non-GAAP or "About <company>" heading in the second half is cut;
- a kept sentence ends with . ! or ?, except in the opening lines, where headlines and sub-headlines
  carry the release's message without punctuation;
- lines that are mostly numbers or dashes, capitals, contact or legal lines are dropped.

Item 2.02 also covers exhibits that are not the quarter's results release: call transcripts,
statistical supplements, delivery reports, pre-announcements. `exhibit_flags` reads clues from the
headline area; `study.pick_releases` uses them to keep one results release per company and quarter.
"""
from __future__ import annotations

import re

_CUT = re.compile(
    r"(forward[- ]looking statements?|safe harbor|cautionary (?:note|statement)|non-gaap financial measures?\b)",
    re.IGNORECASE)
_ABOUT = re.compile(r"^\s*About\s+[A-Z][\w&.,'’ -]{0,60}$", re.MULTILINE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“(])")
_BOILER = re.compile(r"(forward[- ]looking|safe harbor|conference call|webcast|investor relations|press release|"
                     r"www\.|https?://|@|form 10-[kq]|this release|risks and uncertainties|differ materially|"
                     r"trademark|all rights reserved)", re.IGNORECASE)
_NUMBERISH = re.compile(r"[\d$%(),.]|^[—–-]+$")
_TERMINAL = re.compile(r"[.!?][\"”’)]*$")
OPENING = 5  # sentences: headline and sub-headlines may lack closing punctuation

_NOT_RESULTS = re.compile(  # never the quarter's results release
    r"(transcript|statistical supplement|financial (?:data )?supplement|supplemental (?:financial|information|"
    r"data|historical)|assets under management|total investments|investor day|outlook call|production,? "
    r"(?:and|&) deliver|vehicle (?:production|deliveries)|recast|preliminary|pre-?release|pre-?announce|"
    r"to comment on (?:its )?financial performance|delivers [\d,]+ (?:vehicles|cars)|vehicles? delivered)",
    re.IGNORECASE)
_DIVIDEND_ONLY = re.compile(r"(?:raises|declares|increases) (?:its |a )?(?:regular )?(?:quarterly )?dividend",
                            re.IGNORECASE)
_RESULTS = re.compile(
    r"((?:reports?|announces?|posts?)\b.{0,120}\b(?:quarter|results|earnings|fiscal|revenue)|"
    r"(?:first|second|third|fourth|q[1-4])[- ](?:quarter|fiscal|\d{4}).{0,60}(?:results|earnings|update)|"
    r"quarterly results|financial results|fellow shareholders|earnings release)", re.IGNORECASE)
_EXHIBIT_HEADER = re.compile(r"^(?:EX-99[\w.]*|\d+|\S+\.htm|Document|Exhibit 99[\w.]*)$", re.IGNORECASE)


def cut_boilerplate(text: str) -> str:
    """Cut from the first safe-harbor, non-GAAP or "About <company>" heading in the second half of the
    release; earlier mentions are usually inside the narrative and are kept."""
    half = len(text) // 2
    cuts = []
    for m in _CUT.finditer(text):
        if m.start() >= half:
            line_start = text.rfind("\n", 0, m.start()) + 1
            line_end = text.find("\n", m.end())
            if len(text[line_start:line_end if line_end != -1 else len(text)].strip()) < 80:  # a heading
                cuts.append(line_start)
                break
    cuts += [m.start() for m in _ABOUT.finditer(text) if m.start() >= half][:1]
    return text[:min(cuts)] if cuts else text


def is_narrative(s: str, opening: bool = False) -> bool:
    """A sentence of prose: enough words, mostly letters, closing punctuation (outside the opening),
    not a table row, a heading in capitals, or a contact or legal line."""
    words = s.split()
    if not 6 <= len(words) <= 80:
        return False
    if not opening and not _TERMINAL.search(s):
        return False
    chars = [c for c in s if not c.isspace()]
    letters = sum(c.isalpha() for c in chars)
    if letters / len(chars) < 0.65 or sum(bool(_NUMBERISH.search(w)) for w in words) > 0.4 * len(words):
        return False
    if sum(c.isupper() for c in s if c.isalpha()) > 0.6 * letters:  # headings in capitals
        return False
    return not _BOILER.search(s)


def narrative_sentences(text: str) -> list[str]:
    text = cut_boilerplate(text)
    out: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = re.sub(r"\s*\n\s*", " ", block).strip()
        for s in _SENT_SPLIT.split(block):
            s = s.strip(" •·◦-–—*")
            if is_narrative(s, opening=len(out) < OPENING):
                out.append(s)
    return out


def opening(text: str, n: int = 700) -> str:
    """The first n characters of the document after EDGAR's exhibit header lines."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    while lines and _EXHIBIT_HEADER.match(lines[0]):
        lines.pop(0)
    return " ".join(lines)[:n]


def exhibit_flags(text: str) -> dict:
    """Clues from the headline area: does it read like a results release, or like something else filed
    under item 2.02 (a supplement, transcript, delivery report, pre-announcement or dividend notice)?"""
    head = opening(text)
    return {"results_like": bool(_RESULTS.search(head)),
            "not_results": bool(_NOT_RESULTS.search(head[:300])),
            "dividend_only": bool(_DIVIDEND_ONLY.search(head[:300])) and not _RESULTS.search(head)}
