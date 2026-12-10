"""The character's replies, from an OpenAI-compatible chat API (Ollama on this machine by default; for the video
avatar, optionally the model in its GPU container: VideoLlm).

With `acting`, the model is asked to open each reply with how it is said ("[teasing] ..."), which sets the tone of
the voice (cloud_voice) and of the video avatar's voice (flashhead.delivery). Its earlier replies are shown to it the
same way, from the acting the page keeps with each.
With `acting` and a list of `moods` (an avatar's own set), the reply is written first, then a second, short call
picks how it is said from that list (pick_mood).
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlsplit, urlunsplit

import httpx

# The mood words the voices know (cloud_voice's moods and flashhead.MOOD_STRENGTH go by them).
ACTING_HINT = ("Begin every reply with how you say it, in square brackets: one or two of happy, warm, welcoming, playful, "
               "teasing, flirty, shy, delighted, surprised, curious, thoughtful, sad, worried, annoyed, angry, "
               "nervous, calm (for example \"[teasing] ...\" or \"[surprised, then happy] ...\"). "
               "After the brackets, only the spoken words.")
# For an avatar that acts out movements made live (from these words, by a text-to-motion model). It arrives in the
# acting after a bar, "playful | twirls around once".
MOTION_HINT = ("You can move your body. When I ask you to do a movement, do exactly that one: write it inside the "
               "brackets after a bar, in a few words in the third person (\"Jump for me!\" -> \"[playful | jumps up and "
               "down] Whee!\"; \"Twirl!\" -> \"[happy | twirls around once] Like this?\"). You may also move on your own "
               "when it fits, such as a wave hello, a bow or a shrug. Only movements of the body and arms, never "
               "facial expressions; most replies have none.")
# A movement alone in the brackets, with no mood or bar, as the model often writes one: "[waves]", "[slowly
# sits back down]", "[he rises]", "[standing up straight]"; not a mood such as "nervous" or "teasing, then happy".
BARE_MOVEMENT = re.compile(r"(?:s?he |they |\w+ly )?(?:[a-z]+[^su]s\b|[a-z]+ing\s+\w)")

# Picking a mood for a written line from an avatar's own vocabulary: one mood, or a second when the feeling changes
# during the line. The answer is held to the list by a JSON schema (response_format, which Ollama and OpenAI
# enforce: a 3B model left to answer in words often names moods that aren't in it), and worked examples steer it.
PICK_MOOD = ("You direct an animated character's acting. Pick the one mood from the list that best fits how the "
             "character says the line. Only if the feeling clearly changes during the line, give a second one as "
             "\"then\". Choose the "
             "most specific mood that fits.\nMoods: {moods}\nAnswer as JSON: {{\"mood\": ..., \"then\": ... or \"none\"}}.")
PICK_EXAMPLES = [   # (the user's message, the character's line, mood, then); used only if its moods are in the list
    ("I failed my exam today.", "Oh no, I'm so sorry. Come here, tell me what happened.", "sympathetic", "none"),
    ("Guess what, I got the job!", "No way! I knew you could do it, I'm so proud of you!", "excited", "proud"),
    ("You're annoying sometimes.", "And yet you keep coming back to me, don't you?", "teasing", "none"),
    ("Tell me a scary story.", "Every night, something scratched at the door... and last night, it opened.", "menacing", "none"),
]

# What the model is told when the user has gone quiet; the page doesn't keep it in the conversation. Each time
# it is given one kind of move, picked at random: left to itself, a small model asks the same follow-up every time.
SPEAK_UP = ("(I haven't said anything for {quiet} seconds. Say something to me on your own, the way you would when a "
            "real conversation goes quiet: stay with what we were just talking about, and don't start a new topic. "
            "This time, {move}. One or two short sentences, and don't repeat anything you said before. If there's "
            "nothing natural to add, or it's better to leave me be, answer only: PASS)")
SPEAK_UP_MOVES = ["pick up something I said earlier and react to it", "follow up on the last thing we talked about",
                  "ask how something I mentioned is going", "share a small thought or feeling about what we talked about",
                  "tease me a little about something I said", "check softly whether I'm still there"]


@dataclass
class LlmSettings:
    provider: str = "ollama"
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen3.5:4b"
    api_key: str = ""
    temperature: float = 0.8
    max_tokens: int = 150
    timeout_sec: float = 60
    history_messages: int = 12      # earlier messages sent along with each new one
    # without a persona
    system_prompt: str = "You are a friendly conversational character. Reply in 1-3 short sentences."
    reasoning_effort: str = ""      # sent when set: "none" stops a thinking model (Qwen 3.5) from thinking first


@dataclass
class Reply:
    text: str
    acting: str = ""
    engine: str = ""        # the model that answered


class LlmError(RuntimeError):
    pass


class Llm:
    def __init__(self, settings: LlmSettings, client: httpx.AsyncClient):
        self.settings = settings
        self.client = client
        self.url = _ipv4_loopback(settings.base_url.rstrip("/")) + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}

    async def reply(self, text: str, history: list[dict], acting: bool = False,
                    moods: list[str] | None = None, system: str | None = None, motions: bool = False) -> Reply:
        """With acting and moods, the mood is picked from moods once the line is written. system: the character's
        prompt (a persona's), instead of the settings' system_prompt. motions: with acting, the reply may add a
        movement to the mood ("playful | twirls around once"), or one is taken from a *stage direction*."""
        hint = acting and not moods
        motions = motions and hint
        choice = await self._complete(self._messages(text, history, hint, system, motions), self.settings.max_tokens)
        content = (choice.get("message") or {}).get("content") or ""
        if choice.get("finish_reason") == "length":
            content = _drop_unfinished(content)
        mood, words = split_acting(content) if hint else ("", content)
        if motions and "|" not in mood and BARE_MOVEMENT.match(mood.lower()):
            mood = f"| {mood}"
        elif motions and "|" not in mood and (stage := re.search(r"\*([^*]{2,80})\*", words)):
            mood = f"{mood} | {stage.group(1).strip(' []')}"   # "*sits down*", or "*[sits down]*"
        elif not motions:
            mood = mood.partition("|")[0].strip()
        line = clean(words) or content.strip()
        if acting and moods:
            mood = await self.pick_mood(line, moods, text)
        return Reply(line, mood, choice.get("model") or self.settings.model)

    async def pick_mood(self, line: str, moods: list[str], said_to: str = "") -> str:
        """How `line` is said, from `moods`: "excited, then proud", one mood, or "" if the pick fails."""
        allowed = [m for m in dict.fromkeys(moods) if re.fullmatch(r"[a-z][a-z -]{0,29}", m)][:200]
        if not allowed or not line:
            return ""
        messages = [{"role": "system", "content": PICK_MOOD.format(moods=", ".join(allowed))}]
        for user, answer, first, then in PICK_EXAMPLES:
            if first in allowed and (then == "none" or then in allowed):
                messages += [{"role": "user", "content": _pick_question(user, answer)},
                             {"role": "assistant", "content": json.dumps({"mood": first, "then": then})}]
        messages.append({"role": "user", "content": _pick_question(said_to, line)})
        schema = {"type": "json_schema", "json_schema": {"name": "mood", "schema": {
            "type": "object", "properties": {"mood": {"enum": allowed}, "then": {"enum": ["none", *allowed]}},
            "required": ["mood", "then"]}}}
        try:
            try:
                choice = await self._complete(messages, 40, response_format=schema)
            except LlmError:   # an API without JSON schemas: the same question, answered in words
                choice = await self._complete(messages, 40)
        except LlmError as e:
            print(f"[llm] no mood picked: {e}")
            return ""
        return parse_moods((choice.get("message") or {}).get("content") or "", allowed)

    async def speak_up(self, history: list[dict], quiet_s: float, acting: bool = False,
                       moods: list[str] | None = None, system: str | None = None, motions: bool = False) -> Reply | None:
        """Something to say unprompted after the user has been quiet for a while, or None to let it be."""
        prompt = SPEAK_UP.format(quiet=round(quiet_s), move=random.choice(SPEAK_UP_MOVES))
        reply = await self.reply(prompt, history, acting and not moods, system=system, motions=motions)
        reply.text = re.sub(r"\s*\bPASS\b\W*$", "", reply.text).strip()   # it sometimes adds one after a line
        if not reply.text or reply.text.upper().startswith("PASS"):
            return None
        if acting and moods:
            reply.acting = await self.pick_mood(reply.text, moods)
        return reply

    async def warm(self, acting: bool = False, system: str | None = None, motions: bool = False) -> None:
        """Load the model and its system prompt before the first message (Ollama loads models on demand
        and unloads them after 5 idle minutes)."""
        await self._complete(self._messages("hi", [], acting, system, motions and acting), 1)

    def _messages(self, text: str, history: list[dict], acting: bool, system: str | None = None,
                  motions: bool = False) -> list[dict]:
        system = ((system or self.settings.system_prompt) + (" " + ACTING_HINT if acting else "")
                  + (" " + MOTION_HINT if motions else ""))
        keep = self.settings.history_messages
        earlier = [{"role": m.get("role"), "content": _as_written(m, acting, motions)}
                   for m in (history[-keep:] if keep > 0 else [])]
        earlier = [m for m in earlier if m["role"] in ("user", "assistant") and m["content"]]
        return [{"role": "system", "content": system}, *earlier, {"role": "user", "content": text}]

    async def _complete(self, messages: list[dict], max_tokens: int, **extra) -> dict:
        return await self._post(self.url, self.headers, self.settings.model, messages, max_tokens, **extra)

    async def _post(self, url: str, headers: dict, model: str, messages: list[dict], max_tokens: int, **extra) -> dict:
        """The reply's first choice, with the model that wrote it. extra: more request fields (response_format)."""
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": self.settings.temperature,
                **({"reasoning_effort": self.settings.reasoning_effort} if self.settings.reasoning_effort else {}), **extra}
        try:
            r = await self.client.post(url, json=body, headers=headers,
                                       timeout=httpx.Timeout(self.settings.timeout_sec, connect=5))
            r.raise_for_status()
            data = r.json()
            choice = data["choices"][0]
            message = choice.get("message") or {}
        except (httpx.HTTPError, KeyError, IndexError, ValueError, AttributeError) as e:
            raise LlmError(f"{self.settings.provider} at {url}: {e!r}") from e
        message = {**message, "content": _drop_thinking(message.get("content") or "")}
        return {**choice, "message": message, "model": data.get("model") or model}


class VideoLlm(Llm):
    """The chat model in the video avatar's GPU container (provider "modal"). Its address and key come from the
    container once the model is up (endpoint() returns {url, key, model}, or None), and change with every container;
    until then, or if it fails, `fallback` answers."""

    def __init__(self, settings: LlmSettings, client: httpx.AsyncClient, endpoint: Callable[[], dict | None],
                 fallback: Llm):
        super().__init__(settings, client)
        self.url = "the video avatar's GPU container"
        self.endpoint, self.fallback = endpoint, fallback

    async def _complete(self, messages: list[dict], max_tokens: int, **extra) -> dict:
        if e := self.endpoint():
            try:
                return await self._post(e["url"] + "/chat/completions", {"Authorization": f"Bearer {e['key']}"},
                                        e["model"], messages, max_tokens, **extra)
            except LlmError as err:
                print(f"[llm] the video container's model failed; the local one answers: {err}")
        return await self.fallback._complete(messages, max_tokens, **extra)


def split_acting(reply: str) -> tuple[str, str]:
    """'[warm, then teasing] Hi!' -> ('warm, then teasing', 'Hi!'); '[playful | twirls around once] Ta-da!' ->
    ('playful | twirls around once', 'Ta-da!')."""
    m = re.match(r"\s*[\[(]([^\])]{1,160})[\])]\s*", reply)
    return (m.group(1).strip(), reply[m.end():]) if m else ("", reply)


def _as_written(m: dict, acting: bool, motions: bool) -> str:
    """A message of the history as the model is asked to write one: with acting, the character's has how it was said
    in front, "[playful | twirls around once] Ta-da!", when the page kept that with it. A model shown its replies
    without the brackets soon stops writing them, and the movements it was asked for with them."""
    content = (m.get("content") or "").strip()[:1000]
    said = m.get("acting") if acting and m.get("role") == "assistant" else ""
    if not content or not isinstance(said, str):
        return content
    said = re.sub(r"[\[\]]", "", said if motions else said.partition("|")[0]).strip()[:160]
    return f"[{said}] {content}" if said else content


def _pick_question(said_to: str, line: str) -> str:
    return (f'The user says: "{said_to}"\n' if said_to else "") + f'The character answers: "{line}"'


def parse_moods(answer: str, allowed: list[str]) -> str:
    """The mood picker's answer, {"mood": "excited", "then": "proud"} (or the same in words, from an API that
    can't hold it to JSON), as "excited, then proud"; only moods from allowed."""
    def first_named(part: str) -> str | None:   # the allowed mood named first in part
        hits = [(m.start(), w) for w in allowed if (m := re.search(rf"\b{re.escape(w)}\b", part))]
        return min(hits)[1] if hits else None

    try:
        d = json.loads(answer)
        picked = [d.get("mood"), d.get("then")]
    except (ValueError, AttributeError):
        picked = [first_named(part) for part in re.split(r"\bthen\b", answer.lower())[:2]]
    picked = [m for m in picked if isinstance(m, str) and m in allowed]
    return ", then ".join(dict.fromkeys(picked))


def clean(text: str) -> str:
    """Drops stray [moods], which a voice would read out. A *narration* stays, to be shown rather than said
    (text_split), in single asterisks ("*[sits down]*" is one too); an unclosed asterisk is dropped."""
    text = re.sub(r"\*\s*\[([^\]]{1,160})\]\s*\*", r"*\1*", re.sub(r"\*{2,}", "*", text))
    text = re.sub(r"\[[^\]]{1,160}\]", "", text)
    if text.count("*") % 2:
        i = text.rindex("*")
        text = text[:i] + text[i + 1:]
    return re.sub(r"\s{2,}", " ", text).strip()


def _drop_thinking(text: str) -> str:
    """The answer without the model's thinking. A model that always thinks (some Qwen builds do, whatever
    enable_thinking says) writes <think>...</think> before it, mostly empty; a block never closed, cut off by
    max_tokens, leaves no answer."""
    thought, _, answer = text.rpartition("</think>")
    if thought := thought.replace("<think>", "").strip():
        print(f"[llm] it thought first ({len(thought)} characters)")
    return "" if "<think>" in answer else answer.lstrip()


def _drop_unfinished(text: str) -> str:
    """A reply cut off by max_tokens, back to its last whole sentence."""
    ends = list(re.finditer(r"[.!?…。！？](?=\s|$)", text))
    return text[:ends[-1].end()] if ends else text


def _ipv4_loopback(url: str) -> str:
    """On Windows "localhost" resolves to IPv6 first, and Ollama listens on IPv4 only, so every request
    through "localhost" waited about 2 s for the IPv6 attempt to fail."""
    parts = urlsplit(url)
    if parts.hostname != "localhost":
        return url
    return urlunsplit(parts._replace(netloc=parts.netloc.replace("localhost", "127.0.0.1", 1)))
