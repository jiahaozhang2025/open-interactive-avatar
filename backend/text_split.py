"""A reply cut into clips for the character's voice; the sentence splitting is ported from dsh-voice-ai-girlfriend
(github.com/beiyege-01/dsh-voice-ai-girlfriend, Apache-2.0), dsh-plugin/src/client/voice/sentences.ts.

Each sentence is a clip of its own, with a short pause before it (SENTENCE_PAUSE): each clip is voiced on its own,
and its tune starts over, as it should at a sentence's end but not in its middle. A very short sentence ("Oh.") is
joined to the next instead: very short lines go wrong more often in Chatterbox, and a clip has a fixed cost.

Lengths are in English characters: a CJK character counts as three, since a voice says about 13 English characters a
second and 4.5 Chinese ones. The first clip is at most segment_chars (default 48, about 3.5 s of speech), since the
voice starts once it is voiced and the rest are voiced while it is said; a clip after it at most LATER times that
(about 10 s). Only a sentence longer than its limit is cut, at a soft break (comma, colon, space) near it if there is
one, with no pause at the cut.

A *narration* (an action or a description in asterisks, not spoken words) isn't said: the page shows it on screen
instead. The words after one start a clip of their own, with a pause before it about as long as it takes to do what
it says, and they are said as the narration suggests (its "cue": a sigh, a giggle...).
"""
import re

NARRATION = re.compile(r"\*([^*]+)\*")
# a narration in brackets instead, as chat models often write one in Chinese: （轻叹一口气）
BRACKETED = re.compile(r"[（(]([^（）()*]*[一-鿿][^（）()*]*)[）)]")


def starred(text: str) -> str:
    """The reply with a bracketed narration in asterisks, so it is shown and not said, like the others."""
    return BRACKETED.sub(lambda m: f"*{m.group(1).strip()}*", text)

SPLIT_RE = re.compile(r"(?<=[。！？!?；;])|(?<=[.!?…]\s)|(?<=\n)")

SOFT_BREAK = set("，,、：:；; 　")
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]")   # kana, hanzi, hangul
SHORT = 12              # a shorter sentence (under a second) is joined to the next
LATER = 3               # a clip after the first is at most this many times segment_chars
SENTENCE_PAUSE = 0.2    # seconds between two sentences, on top of the quiet the voice leaves at each end
QUOTES = "\"'“”‘’「」『』"


def width(text: str) -> int:
    """How long text takes to say, in English characters."""
    return len(text) + 2 * len(CJK.findall(text))


def pause_for(narration: str) -> float:
    """The pause for a narration between the spoken words, in seconds: 0.4 for *smiles*, up to 1.6 for a long one."""
    return round(min(1.6, max(0.4, 0.25 + 0.03 * width(narration.strip()))), 2)


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = [p.strip() for p in SPLIT_RE.split(text) if p and p.strip()]
    # filter pure-punctuation junk (DSH pure-punctuation filter)
    out = [p for p in parts if re.search(r"[\w一-鿿]", p)]
    return out or [text]


def chunk_segments(text: str, segment_chars: int = 48) -> list[str]:
    return speaking(text, segment_chars)[0]


def speaking(text: str, segment_chars: int = 48) -> tuple[list[str], list[float], list[str]]:
    """The spoken words in clips; the pause before each, in seconds; and each one's cue, the narration before the
    words it is part of ("" if none)."""
    segments: list[str] = []
    pauses: list[float] = []
    cues: list[str] = []
    pause, cue, at = 0.0, "", 0
    for m in [*NARRATION.finditer(text), None]:
        words = text[at:m.start() if m else len(text)]
        if re.search(r"[\w一-鿿]", words):
            new = _spoken(words, segment_chars, first=not segments)
            pauses += [pause if segments else 0.0] + [p for _, p in new[1:]]
            segments += [s for s, _ in new]
            cues += [cue] * len(new)
            pause, cue = 0.0, ""
        if m:
            pause = max(pause, pause_for(m.group(1)))
            cue = f"{cue} {m.group(1).strip()}".strip()
            at = m.end()
    return segments, pauses, cues


def _spoken(text: str, segment_chars: int, first: bool) -> list[tuple[str, float]]:
    """The spoken words between two narrations as clips, each with the pause before it: a sentence each, the very short
    ones joined to the next (or the last to the one before), and a sentence too long for its clip cut."""
    sentences: list[str] = []
    for s in split_sentences(text):
        s = _unquoted(s)
        if not s:
            continue
        if sentences and width(sentences[-1]) < SHORT:
            sentences[-1] = _join(sentences[-1], s)
        else:
            sentences.append(s)
    if len(sentences) > 1 and width(sentences[-1]) < SHORT:
        last = sentences.pop()
        sentences[-1] = _join(sentences[-1], last)
    out: list[tuple[str, float]] = []
    longest = LATER * segment_chars
    for s in sentences:
        limit = segment_chars if first and not out else longest
        pieces = _cut(s, limit) if width(s) > limit else [s]
        if len(pieces) > 1 and limit < longest:   # only the first piece need be short
            rest = s[len(pieces[0]):].strip() if s.startswith(pieces[0]) else " ".join(pieces[1:])
            pieces = [pieces[0], *_cut(rest, longest)]
        out += [(p, SENTENCE_PAUSE if out and k == 0 else 0.0) for k, p in enumerate(pieces)]
    return out


def _unquoted(sentence: str) -> str:
    """A sentence without the quote marks around the spoken words ("Hi," he... / “Hi!”), which aren't said."""
    return re.sub(f"[{QUOTES}]", "", sentence).strip()


def rejoin(segments: list[str], pauses: list[float], longest: int, cues: list[str] | None = None):
    """Clips with no pause between them (the pieces of a cut sentence) joined again while they fit in longest, for a
    voice that streams (Chatterbox in the video), whose first words come as soon however long the line is.
    Returns (segments, pauses, cues)."""
    cues = cues or [""] * len(segments)
    out: list[str] = []
    gaps: list[float] = []
    said: list[str] = []
    for text, pause, cue in zip(segments, pauses, cues):
        if out and not pause and cue == said[-1] and width(out[-1]) + width(text) + 1 <= longest:
            out[-1] = _join(out[-1], text)
        else:
            out.append(text)
            gaps.append(pause)
            said.append(cue)
    return out, gaps, said


def _join(buf: str, sentence: str) -> str:
    space = buf[-1:].isascii() and not re.match(r"^[。！？!?；;，,.]", sentence)   # none between CJK sentences
    return f"{buf} {sentence}" if buf and space else buf + sentence


def _cut(sentence: str, limit: int) -> list[str]:
    """A sentence longer than limit in pieces of about limit, each ending at a soft break: the last one within limit
    if that leaves at least a third of it, or else the first one past it, up to half as long again. Only a stretch with
    neither is cut at limit. English has a space near any limit; Chinese has only its commas, and a cut elsewhere can
    split a word (几个周|末)."""
    pieces, start = [], 0
    while start < len(sentence):
        end, w = start, 0
        while end < len(sentence) and w + width(sentence[end]) <= limit:
            w += width(sentence[end])
            end += 1
        end = max(end, start + 1)
        if width(sentence[end:]) >= 12:  # else rather a slightly long piece than a clipped word or two after it
            breaks = [i for i in range(start + 2, len(sentence)) if sentence[i - 1] in SOFT_BREAK]
            within = [i for i in breaks if i <= end and width(sentence[start:i]) >= limit // 3]
            past = [i for i in breaks if i > end and width(sentence[start:i]) <= limit * 3 // 2]
            end = within[-1] if within else past[0] if past else end
        if width(sentence[end:]) < 12:
            end = len(sentence)
        pieces.append(sentence[start:end].strip())
        start = end
    return [p for p in pieces if p]
