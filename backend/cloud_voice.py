"""A character's voice cloned from a reference clip by a model on a Modal GPU of its own (tools/talkinghead_modal/):
Qwen3-TTS (qwen3, the default), VoxCPM2 (voxcpm2), or CosyVoice 3 (cosyvoice, Chinese only).

A voice that uses one names its clip in personas.json: {"clone": {"reference": "assets/voices/x.wav", "text": "what
the clip says"}, "kokoro_voice": ...}. tts.clone_engine picks the model, and "engine" in the voice overrides it;
{"cosyvoice": {...}} is the same as {"clone": {...}, "engine": "cosyvoice"}. A container is started by warm() when
a chat opens or a call begins, which takes a minute or two from cold (see the README); until it answers, the lines
come from the character's Kokoro voice instead. One container voices every persona, each by its clip, which it is
sent the first time it hears of that voice (with its words, except to Qwen3-TTS).
"""
from __future__ import annotations

import asyncio
import functools
import hashlib
import re
import threading
import time
from pathlib import Path

UP_S = 280                      # a container stays up 300 s after its last line (scaledown_window)
WARM_LINE = {"en": "Hi there.", "zh": "你好呀。"}


def _mood(acting: str, moods: list[tuple[str, str]]) -> str:
    """The way to say it for the first of the reply's mood words that has one (llm.ACTING_HINT's words, by their
    start, or the Chinese ones a chat model answering in Chinese writes instead), or ""."""
    for word in re.findall(r"[a-z]+|[一-鿿]+", acting.lower()):
        for stems, how in moods:
            if (re.match if word.isascii() else re.search)(stems, word):   # Chinese comes as one run: 有点害羞
                return how
    return ""


ANGRY, SAD, WORRIED, SHY = "angr|annoy|furious|生气|恼|愤", "sad|难过|伤心|委屈", "worri|nervous|担心|紧张|焦", "shy|害羞|羞"
PLAYFUL, SURPRISED = "flirt|teas|playful|俏皮|调皮|撒娇|逗", "surpris|惊"
HAPPY, WARM = "happ|delight|excit|welcom|开心|高兴|兴奋|欢", "warm|温柔|温暖|关切|关心"


class Engine:
    """How one model's container is called. Calm, curious and thoughtful lines are said as the voice is."""
    name = app = ""
    languages = ("en", "zh")
    moods: list[tuple[str, str]] = []
    transcript = True       # the clip is sent with the words it says

    def how(self, acting: str, language: str) -> str:
        return _mood(acting, self.moods)

    def speak(self, service, text, language, voice, how, reference=b"", reference_text="") -> dict:
        raise NotImplementedError


class Qwen3(Engine):
    """Qwen3-TTS's Base model under vLLM-Omni: a clone takes no instruction, so the mood comes from the words. It
    clones a voice from its voice print alone: the clip goes without its words, which vLLM-Omni takes as x-vector
    cloning. With them, each line went on from the clip as said in it, calmly, and a line said otherwise (flustered,
    laughing, excited) often came out in someone else's voice (see the README)."""
    name, app = "qwen3", "qwen3-tts-voice"
    transcript = False

    def how(self, acting, language):
        return ""

    def speak(self, service, text, language, voice, how, reference=b"", reference_text=""):
        return service.speak.remote(text, language, voice, reference, reference_text)


class VoxCpm2(Engine):
    """VoxCPM2: a clone said in a style, in the line's language."""
    name, app = "voxcpm2", "voxcpm2-voice"
    moods = [(ANGRY, "angry, sharp tone|语气生气"), (SAD, "gentle and sympathetic, a little sad|语气温柔又心疼"),
             (WORRIED, "nervous and worried|语气紧张担心"), (SHY, "shy and soft|语气害羞轻柔"),
             (PLAYFUL, "teasing and playful|俏皮地逗人"), (SURPRISED, "surprised|语气惊讶"),
             (HAPPY, "sounding happy and delighted|语气开心雀跃"), (WARM, "warm and tender|语气温柔")]

    def how(self, acting, language):
        both = _mood(acting, self.moods)
        return both.split("|")[language == "zh"] if both else ""

    def speak(self, service, text, language, voice, how, reference=b"", reference_text=""):
        return service.speak.remote(text, voice, how, False, reference, reference_text)


class CosyVoice(Engine):
    """CosyVoice 3, for Chinese: the mood as an instruction in Chinese."""
    name, app = "cosyvoice", "cosyvoice-voice"
    languages = ("zh",)
    moods = [(ANGRY, "请用生气的语气说这句话。"), (SAD, "请用难过的语气说这句话。"), (WORRIED, "请用紧张担心的语气说这句话。"),
             (SHY, "请用害羞的语气说这句话。"), (PLAYFUL, "请用俏皮撒娇的语气说这句话。"), (SURPRISED, "请用惊讶的语气说这句话。"),
             (HAPPY, "请用开心的语气说这句话。"), (WARM, "请用温柔的语气说这句话。")]

    def speak(self, service, text, language, voice, how, reference=b"", reference_text=""):
        return service.speak.remote(text, voice, how, reference, reference_text)


ENGINES = {e.name: e for e in (Qwen3(), VoxCpm2(), CosyVoice())}


def clone_of(voice: dict, default: str) -> tuple[Engine, dict] | tuple[None, None]:
    """The engine and clip a voice is cloned with, or (None, None) for a voice that is only Kokoro's."""
    spec = voice.get("clone") or voice.get("cosyvoice")
    if not spec:
        return None, None
    name = voice.get("engine") or ("cosyvoice" if "clone" not in voice else default)
    return ENGINES.get(name), spec


@functools.lru_cache(maxsize=64)
def _clip_id(path: str, mtime_ns: int, size: int, text: str) -> str:
    """A clip's name by its bytes and its words (path alone when there's no such file); mtime_ns and size are the
    cache key, so a changed file is read again."""
    held = hashlib.sha256(Path(path).read_bytes()).hexdigest() if size else path
    return hashlib.sha256(f"{held}|{text}".encode("utf-8")).hexdigest()[:12]


class CloudVoice:
    """One model's container, for every voice cloned with it."""

    def __init__(self, root: Path, engine: Engine):
        self.root = root
        self.engine = engine
        self._last = 0.0            # when a container last answered
        self.error = ""             # why it last failed (to start or to say a line), until it next answers
        self._service = None
        self._warming: threading.Thread | None = None
        self._lock = threading.Lock()
        self._turn = asyncio.Lock()     # one line at a time, in the order asked for, as the container voices them

    def _voice(self):
        import modal
        with self._lock:
            if self._service is None:
                self._service = modal.Cls.from_name(self.engine.app, "Voice")()
            return self._service

    def _words(self, spec: dict) -> str:
        return spec["text"] if self.engine.transcript else ""

    def voice_id(self, spec: dict) -> str:
        """The voice's name in the container: its clip's, so its two languages share it. It goes by what the clip
        holds and the words sent with it, so a new clip saved over the old one is a new voice, in the container and in
        the clips cached here."""
        path = self.root / spec["reference"]
        try:
            stat = path.stat()
        except OSError:
            return _clip_id(spec["reference"], 0, 0, self._words(spec))
        return _clip_id(str(path), stat.st_mtime_ns, stat.st_size, self._words(spec))

    def _speak(self, text: str, language: str, spec: dict, how: str = "") -> bytes:
        service, voice = self._voice(), self.voice_id(spec)
        out = self.engine.speak(service, text, language, voice, how)
        if out.get("need_reference"):           # a new container: the clip first
            reference = (self.root / spec["reference"]).read_bytes()
            out = self.engine.speak(service, text, language, voice, how, reference, self._words(spec))
        self._last = time.time()
        self.error = ""
        return out["wav"]

    @property
    def up(self) -> bool:
        return time.time() - self._last < UP_S

    def warm(self, spec: dict, language: str) -> None:
        """Starts the container (if it isn't up) and gives it the voice, in the background."""
        if time.time() - self._last < UP_S - 60:
            return
        with self._lock:
            if self._warming and self._warming.is_alive():
                return
            if language not in self.engine.languages:
                language = self.engine.languages[0]

            def run():
                t = time.time()
                try:
                    self._speak(WARM_LINE[language], language, spec)
                    print(f"[{self.engine.name}] up in {time.time() - t:.0f} s")
                except Exception as e:
                    self.error = _why(e)
                    print(f"[{self.engine.name}] failed to start: {e!r}")
            self._warming = threading.Thread(target=run, daemon=True)
            self._warming.start()

    async def ready(self, spec: dict, language: str, timeout: float = 150) -> bool:
        """Starts the container if it isn't up, and waits until the voice is (False if it fails or takes too long)."""
        self.warm(spec, language)
        end = time.time() + timeout
        while not self.up and time.time() < end and self._warming and self._warming.is_alive():
            await asyncio.sleep(0.5)
        return self.up

    async def clip(self, text: str, language: str, spec: dict, how: str = "") -> bytes | None:
        """The line as WAV, or None while the container is starting (or if it fails), for the Kokoro voice."""
        if language not in self.engine.languages:
            return None
        if not self.up:
            self.warm(spec, language)
            return None
        try:
            async with self._turn:
                return await asyncio.to_thread(self._speak, text, language, spec, how)
        except Exception as e:
            self.error = _why(e)
            print(f"[{self.engine.name}] {e!r}; the Kokoro voice instead")
            self._last = 0.0
            return None


def _why(e: Exception) -> str:
    """A failure in a few words for the page (not a missing clip, which the bridge checks before it gets here)."""
    return (str(e) or type(e).__name__).splitlines()[0][:160]
