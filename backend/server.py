"""open-interactive-avatar bridge: the web page, the character's chat, and voice clips.

  GET  /api/health   what is configured and ready
  GET  /api/voices   the voices/<name>/ folders
  GET  /api/personas the characters, each a contact (personas.json)
  POST /api/photo    {persona, photo}: one of the album's photos becomes the character's photo (and video call face)
  POST /api/warmup   {acting, persona, language, call} -> loads the chat model, and for a call the voice too
  POST /api/chat     {text, history, acting, persona, language} -> {reply, acting, segments, pauses, cues}, in
                     character and in that language (en or zh); pauses: seconds of quiet before each segment (a
                     sentence's end, or an action in asterisks between the words); cues: the action before each
  POST /api/speak_up {history, quiet_s, acting, persona, language} -> the same, or {reply: null}: something the
                     character says unprompted
  POST /api/tts      {text, voice, acting} -> one voice clip (WAV: a cloned voice, or Kokoro)
  POST /api/forget   {persona} -> {deleted}: deletes the voice clips cached of the character's lines (the chat was
                     cleared)
  WS   /api/video/live?preset=best&persona=<id>   the continuous video, while the page is open (backend/flashhead.py)
  WS   /api/listen?language=zh   hands-free listening: the mic in, "speech" and "text" events out (backend/listen.py)

The page is served at /app/, its assets at /assets/, and your private photos (config.PRIVATE's photos/) at
/yours/photos/.
Run: python -m uvicorn backend.server:app --host 127.0.0.1 --port 8001
"""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import io
import json
import struct
import time
import urllib.parse
import wave
from contextlib import asynccontextmanager

import numpy as np

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import personas as persona_book
from .config import CONFIG, PRIVATE, ROOT, section
from .cloud_voice import ENGINES, CloudVoice
from .flashhead import PRESETS as VIDEO_PRESETS, REFERENCE_TEXT, FlashHead, delivery, language_of, model_pcm
from .listen import Ear, ListenSettings
from .llm import Llm, LlmError, LlmSettings, VideoLlm
from .text_split import LATER, rejoin, speaking, starred
from .tts import Clip, Tts, TtsError, TtsSettings

PERSONA = CONFIG.get("persona", {})
SEGMENT_CHARS = PERSONA.get("segment_chars", 48)   # clips of about 3 s, so the first one is ready soon
# Two tiers: text chats and voice calls use the chat model in "llm" and the character's own voice (cloned on Modal,
# or Kokoro); a video call ("cloud") can use another chat model ("cloud.llm": the settings that differ, such as
# base_url, model, api_key; with provider "modal", the model is served in its GPU container) and an emotional voice
# in that container ("cloud.voice": "chatterbox", or "kokoro" for the character's own voice). Chinese lines have their
# own ("cloud.voice_zh"): by default the character's own voice from personas.json, as Chatterbox's Chinese sounds much
# worse.
CLOUD = CONFIG.get("cloud", {})
CLOUD_VOICE = CLOUD.get("voice", "kokoro")
CLOUD_VOICE_ZH = CLOUD.get("voice_zh", "persona")
LLM_FIELDS = {f.name for f in dataclasses.fields(LlmSettings)}
CLOUD_LLM = {k: v for k, v in CLOUD.get("llm", {}).items() if k in LLM_FIELDS}
# Some characters have a chat model of their own, in every chat and call whatever the tier ("persona_llm": {"personas":
# [ids], "llm": the settings that differ from "llm"}), such as a larger hosted model for some of them.
OWN_LLM = {k: v for k, v in CONFIG.get("persona_llm", {}).get("llm", {}).items() if k in LLM_FIELDS}
OWN_LLM_PERSONAS = set(CONFIG.get("persona_llm", {}).get("personas", [])) if OWN_LLM else set()

PERSONAS: dict[str, persona_book.Persona] = {}
_personas_read = None                   # (file, its mtime) when PERSONAS was read

llms: dict[str, Llm] = {}
tts: Tts | None = None
flashhead = FlashHead()
ear = Ear(section(ListenSettings, "listen"))
cloud_voices = {name: CloudVoice(ROOT, engine) for name, engine in ENGINES.items()}


def personas_now() -> dict[str, persona_book.Persona]:
    """The contacts as personas.json has them now: read again whenever the file (or which file) changes, so editing
    or moving it needs no restart. Files a character names that aren't there are printed once and shown on the page."""
    global _personas_read
    file = persona_book.path()
    try:
        read = (file, file.stat().st_mtime_ns)
    except OSError:
        read = (file, 0)
    if read == _personas_read:
        return PERSONAS
    fresh = persona_book.load(file)
    if _personas_read:
        print(f"[personas] {file.name} changed: {', '.join(fresh) or 'no contacts'}", flush=True)
    _personas_read = read
    PERSONAS.clear()
    PERSONAS.update(fresh)
    for p in fresh.values():
        if problems := p.problems():
            print(f"[personas] {p.id}: missing {', '.join(problems)}", flush=True)
        if tts:
            _add_voices(p)
    # the video container serves the cloud model for video calls, unless every persona has a chat model of its own
    video_chat = CLOUD_LLM.get("provider") == "modal" and any(p not in OWN_LLM_PERSONAS for p in fresh)
    flashhead.set_llm(CLOUD_LLM.get("model", "") if video_chat else "")
    return PERSONAS


# Code and settings are read once, at start: a bridge left running after they change runs the old ones (and looks
# for files where they used to be), so /api/health lists what changed and the page asks for a restart.
def _code_stamps() -> dict[str, int]:
    files = [*sorted((ROOT / "backend").glob("*.py")), ROOT / "config.json"]
    return {f.relative_to(ROOT).as_posix(): f.stat().st_mtime_ns for f in files if f.is_file()}


STARTED_WITH = _code_stamps()


def changed_since_start() -> list[str]:
    now = _code_stamps()
    return sorted(k for k in now.keys() | STARTED_WITH.keys() if now.get(k) != STARTED_WITH.get(k))


personas_now()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global tts
    async with httpx.AsyncClient() as client:
        local = section(LlmSettings, "llm")
        llms["local"] = Llm(local, client)
        cloud = dataclasses.replace(local, **{"reasoning_effort": "", **CLOUD_LLM})   # the local model's thinking switch isn't the cloud's
        if cloud.provider == "modal":
            llms["cloud"] = VideoLlm(cloud, client, flashhead.llm_endpoint, llms["local"])
        else:
            llms["cloud"] = Llm(cloud, client) if CLOUD_LLM else llms["local"]
        if OWN_LLM_PERSONAS:
            llms["persona"] = Llm(dataclasses.replace(local, **{"reasoning_effort": "", **OWN_LLM}), client)
        tts = Tts(section(TtsSettings, "tts"), ROOT, cloud_voices)
        for p in personas_now().values():
            _add_voices(p)
        tts.start()
        yield
        await asyncio.to_thread(flashhead.shutdown)    # stopped mid-call: its container goes now, not in 5 min


app = FastAPI(title="open-interactive-avatar bridge", lifespan=lifespan)


class ChatIn(BaseModel):
    text: str
    history: list[dict] = []
    acting: bool = False    # also return how the reply is said (a mood for the face and voice)
    moods: list[str] = []   # with acting: pick that mood from these once the reply is written (an avatar's own set)
    motions: bool = False   # with acting: the reply may add a movement, for an avatar that acts them out
    tier: str = "local"     # local, or cloud for a video call
    persona: str = ""       # whose character answers (personas.json); none: llm.system_prompt
    language: str = "en"    # the language the character answers in: en or zh


class SpeakUpIn(BaseModel):
    history: list[dict] = []
    quiet_s: float = 30     # how long the user has been quiet
    acting: bool = False
    moods: list[str] = []
    motions: bool = False
    tier: str = "local"
    persona: str = ""
    language: str = "en"


class WarmupIn(BaseModel):
    acting: bool = False
    motions: bool = False
    tier: str = "local"
    persona: str = ""
    language: str = "en"
    call: str = ""          # "voice" or "video" when a call starts


class SpeechIn(BaseModel):
    text: str
    voice: str = "default"
    acting: str = ""        # the reply's mood, for a voice that can be told it


class ForgetIn(BaseModel):
    persona: str


class PhotoIn(BaseModel):
    persona: str
    photo: str              # one of the character's photos (the photo or one in the album)


@app.get("/api/health")
def health():
    return {"status": "ok",
            "llm": {tier: {"provider": m.settings.provider, "model": m.settings.model, "url": m.url}
                    for tier, m in llms.items()},
            "cloud_voice": CLOUD_VOICE,
            "tts": {"kokoro": tts.kokoro is not None, "kokoro_zh": tts.kokoro_zh is not None, "cloud": {name: c.up for name, c in cloud_voices.items()}},
            "video": {"presets": list(VIDEO_PRESETS), "states": {p: flashhead.state(p) for p in VIDEO_PRESETS}},
            "default_voice": PERSONA.get("default_voice", "default"),
            "restart": changed_since_start()}


@app.get("/api/voices")
def voices():
    return {"voices": tts.voices()}


@app.post("/api/warmup")
async def warmup(inp: WarmupIn):
    """The character's chat model; for a call, all it needs to answer at once too: its voice, Kokoro and the speech
    recognizer. The page shows a call as ringing until this returns."""
    # a voice on Modal starts when the chat opens, so it is likely up by the time a call begins (it takes 1-2 min)
    persona = personas_now().get(inp.persona)
    cloud, spec = tts.cloud_for(persona.voice_names().get(inp.language, "")) if persona else (None, None)
    waits = []
    if cloud and (cloud.root / spec["reference"]).is_file():     # (without its clip: the stand-in voice, at once)
        cloud.warm(spec, inp.language)
        if inp.call:
            waits.append(cloud.ready(spec, inp.language))
    if inp.call:
        waits += [tts.ready(), asyncio.to_thread(ear.load)]
    ready = asyncio.gather(*waits, return_exceptions=True)
    try:
        await _llm(inp.tier, inp.persona).warm(inp.acting, system=_system(inp.persona, inp.language),
                                               motions=inp.motions)
    except LlmError as e:
        await ready
        return {"llm": False, "error": str(e)}
    await ready
    return {"llm": True}


@app.post("/api/chat")
async def chat(inp: ChatIn):
    text = inp.text.strip()
    if not text:
        raise HTTPException(400, "empty message")
    llm = _llm(inp.tier, inp.persona)
    try:
        reply = await llm.reply(text, inp.history, inp.acting, inp.moods, system=_system(inp.persona, inp.language),
                                motions=inp.motions)
    except LlmError as e:
        raise HTTPException(502, f"chat model unavailable: {e}") from e
    return _reply(llm, reply, inp.acting)


@app.post("/api/speak_up")
async def speak_up(inp: SpeakUpIn):
    """After the user has been quiet a while: a line the character says unprompted, or {reply: null} if it lets it
    be."""
    llm = _llm(inp.tier, inp.persona)
    try:
        reply = await llm.speak_up(inp.history, inp.quiet_s, inp.acting, inp.moods,
                                   system=_system(inp.persona, inp.language), motions=inp.motions)
    except LlmError as e:
        raise HTTPException(502, f"chat model unavailable: {e}") from e
    return _reply(llm, reply, inp.acting) if reply else {"reply": None}


def _llm(tier: str, persona: str = "") -> Llm:
    """The chat model for the character: its own if persona_llm gives it one, else the tier's."""
    return llms["persona"] if persona in OWN_LLM_PERSONAS else llms.get(tier, llms["local"])


@app.get("/api/personas")
def personas():
    """The contacts, from personas.json: everything but their character prompts."""
    return {"personas": [p.public() for p in personas_now().values()]}


def _system(persona: str, language: str) -> str | None:
    """The character's prompt, in the language it answers in; None for no persona (llm.system_prompt)."""
    p = personas_now().get(persona)
    return p.system(language) if p else None


def _add_voices(p: persona_book.Persona) -> None:
    for language, name in p.voice_names().items():
        tts.add_voice(name, p.voice.get(language) or p.voice.get("en", {}))


def _reply(llm: Llm, reply, acting: bool) -> dict:
    text = starred(reply.text)
    segments, pauses, cues = speaking(text, SEGMENT_CHARS)
    out = {"reply": text, "segments": segments, "pauses": pauses, "cues": cues,
           "engine": reply.engine or llm.settings.model}
    if acting:
        out["acting"] = reply.acting
    return out


@app.post("/api/tts")
async def speech(inp: SpeechIn, request: Request):
    # Clips are voiced one at a time, so the clips of a reply that was cut off (the page stops waiting for them)
    # are dropped, not voiced ahead of the next reply's
    work = asyncio.create_task(_clip(inp))
    while not (await asyncio.wait({work}, timeout=0.2))[0]:
        if await request.is_disconnected():
            work.cancel()
            return Response(status_code=499)
    clip = work.result()
    # X-Stand-In: why a cloned voice's line came in its Kokoro voice (the page says so unless it is "starting")
    headers = {"X-Stand-In": urllib.parse.quote(clip.stand_in)} if clip.stand_in else None
    return FileResponse(clip.path, media_type=clip.mime, headers=headers)


@app.post("/api/photo")
def set_photo(inp: PhotoIn):
    """The character's photo, chosen in the album: saved in your personas file, and the next video call animates
    it."""
    p = personas_now().get(inp.persona)
    if not p:
        raise HTTPException(404, f"no persona {inp.persona!r}")
    if inp.photo not in (p.photo, *p.photos) or not persona_book.local_file(inp.photo)             or not persona_book.local_file(inp.photo).is_file():
        raise HTTPException(400, "not one of this character's photos")
    if persona_book.path() == persona_book.EXAMPLE:
        raise HTTPException(409, "the example personas aren't changed from the app; make your own personas.json")
    persona_book.set_photo(p.id, inp.photo)
    return personas_now()[p.id].public()


@app.post("/api/forget")
def forget(inp: ForgetIn):
    """The character's chat was cleared: the clips of its lines go too (cache/), in each of its voices."""
    p = personas_now().get(inp.persona)
    if not p:
        raise HTTPException(404, f"no persona {inp.persona!r}")
    return {"deleted": tts.forget(p.voice_names().values())}


@app.websocket("/api/listen")
async def listen(ws: WebSocket):
    """Hands-free listening (backend/listen.py). Page -> bridge: the mic as binary messages (16 kHz mono int16),
    and {"speaking": true/false} (or the older {"her": ...}) as the character starts and stops speaking. Bridge -> page:
    {"type": "ready"} once the models are loaded, {"type": "speech"} when someone starts talking, then {"type": "text", text, ms} when they stop (text is
    "" when it was only noise)."""
    await ws.accept()
    out: asyncio.Queue = asyncio.Queue()       # everything to the page goes through one sender, in order

    async def to_page():
        while True:
            await ws.send_json(await out.get())

    hearing = asyncio.Lock()                    # one transcription at a time, in the order they were said
    language = ws.query_params.get("language")  # else the settings' (listen.language)

    async def transcribe(audio):
        async with hearing:
            t = time.perf_counter()
            text = await asyncio.to_thread(ear.transcribe, audio, language)
            out.put_nowait({"type": "text", "text": text, "ms": round((time.perf_counter() - t) * 1000)})

    sender = asyncio.create_task(to_page())
    try:
        try:
            await asyncio.to_thread(ear.load)
        except Exception as e:
            out.put_nowait({"type": "error", "error": f"listening unavailable: {e}"})
            await asyncio.sleep(0.1)
            return
        segmenter = ear.segmenter()
        out.put_nowait({"type": "ready"})
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                for kind, audio in segmenter.feed(msg["bytes"]):
                    if kind == "speech":
                        out.put_nowait({"type": "speech"})
                    else:
                        asyncio.create_task(transcribe(audio))
            elif msg.get("text"):
                said = json.loads(msg["text"])
                segmenter.speaking = bool(said.get("speaking", said.get("her")))
    except WebSocketDisconnect:
        pass
    finally:
        sender.cancel()


@app.websocket("/api/video/live")
async def video_live(ws: WebSocket):
    """The character's continuous video, from page load to close (backend/flashhead.py): FlashHead animating its
    video_face or photo (?persona=<id>; the service's default face when it has neither).
    Page -> bridge, JSON: {"at": frame shown}, {"say": {id, segments, pauses, cues, voice, acting}}, {"cut": id},
    {"pause": true}, {"resume": true}. Bridge -> page: JSON events (live, audio, line, cut, end, error), and each
    frame as a binary message: its number (uint32, little-endian), then the JPEG. A line's voice comes with its
    "line" event when the container voices it (Chatterbox), else in an "audio" event from the bridge's own voices
    (a cloned voice, or Kokoro)."""
    preset = ws.query_params.get("preset", "best")
    await ws.accept()
    if preset not in VIDEO_PRESETS:
        await ws.close(1008, f"unknown video preset {preset!r}")
        return
    loop = asyncio.get_running_loop()
    events: asyncio.Queue = asyncio.Queue()

    def emit(event: dict) -> None:            # from the Modal worker thread, or from here
        loop.call_soon_threadsafe(events.put_nowait, event)

    async def to_page():
        while True:
            event = await events.get()
            if event["type"] == "frames":
                for k, jpg in enumerate(event["frames"]):
                    await ws.send_bytes(struct.pack("<I", event["start"] + k) + jpg)
            else:
                if isinstance(event.get("audio"), bytes):
                    event = {**event, "audio": base64.b64encode(event["audio"]).decode("ascii")}
                await ws.send_json(event)

    cut: set[str] = set()
    speaking = asyncio.Lock()

    async def say(line_id: str, segments: list[str], pauses: list[float], cues: list[str], voice: str, acting: str):
        """Each clip goes to the page and into the video's timeline as soon as it is voiced, in order: voiced in
        the container with the reply's mood (Chatterbox), in pieces of about a second as they come, or here in the
        character's voice (Kokoro, or for Chinese its own Chinese voice: cloud.voice_zh). A pause (for an action
        between the words) is that much silence on the timeline before the clip, with the mouth still. A clip's cue
        (what the character does before it) sets its feeling when it says one, else the reply's mood does."""
        chinese = language_of(" ".join(segments)) == "zh"
        async with speaking:
            if (CLOUD_VOICE_ZH if chinese else CLOUD_VOICE) == "chatterbox":
                await timbre(voice)
                segments, pauses, cues = rejoin(segments, pauses, LATER * SEGMENT_CHARS, cues)   # it streams
                for part, (text, pause, cue) in enumerate(zip(segments, pauses, cues)):
                    if pause > 0:
                        call.send({"narrate": _silence(pause), "id": line_id, "last": False})
                    exaggeration, cfg = delivery(acting, cue)
                    call.send({"speak": text, "voice": voice, "language": language_of(text), "cfg": cfg,
                               "exaggeration": exaggeration, "id": line_id, "part": part,
                               "last": part == len(segments) - 1, "stream": True})
                return
            for part, (text, pause, cue) in enumerate(zip(segments, pauses, cues)):
                if line_id in cut:
                    return
                try:
                    clip = await _clip(SpeechIn(text=text, voice=voice, acting=f"{cue} {acting}".strip()))
                except HTTPException as e:
                    emit({"type": "error", "id": line_id, "error": e.detail})
                    return
                audio = clip.path.read_bytes()
                pcm = await asyncio.to_thread(model_pcm, audio)
                if pause > 0 and audio[:4] == b"RIFF":
                    audio = _after_silence(audio, pause)
                    pcm = np.concatenate([np.zeros(int(16000 * pause), pcm.dtype), pcm])
                if line_id in cut:
                    return
                emit({"type": "audio", "id": line_id, "part": part, "last": part == len(segments) - 1,
                      "mime": clip.mime, "audio": base64.b64encode(audio).decode("ascii"), "stand_in": clip.stand_in})
                call.send({"say": pcm.tobytes(), "id": line_id, "part": part})

    async def timbre(voice: str):
        """The character's timbre for the container's voice: its local voice reading a few sentences, sent once per
        call (a line waits for it, so it never goes out before the timbre)."""
        if CLOUD_VOICE != "chatterbox":
            return
        if voice not in call.references:
            async def send(to):
                reference = await _clip(SpeechIn(text=REFERENCE_TEXT, voice=voice))
                if reference.stand_in == "starting":    # its own voice, not the stand-in's, for the whole call
                    cloud, spec = tts.cloud_for(voice)
                    if cloud and await cloud.ready(spec, "en"):
                        reference = await _clip(SpeechIn(text=REFERENCE_TEXT, voice=voice))
                if reference.stand_in:
                    emit({"type": "stand_in", "stand_in": reference.stand_in})
                to.send({"reference": reference.path.read_bytes(), "voice": voice})
            call.references[voice] = asyncio.create_task(send(call))
        await call.references[voice]

    async def start(reset: bool):
        nonlocal call
        call = await asyncio.to_thread(flashhead.start, preset, reset, emit, face)
        asyncio.create_task(timbre(first_voice))      # learnt while the avatar is idle, not on its first line

    async def resume():
        await asyncio.to_thread(call.done.wait, 10)
        await start(False)

    first_voice = ws.query_params.get("voice") or PERSONA.get("default_voice", "default")
    face = _face(ws.query_params.get("persona", ""))
    flashhead.opened(preset)
    sender = asyncio.create_task(to_page())
    call, paused = None, False
    try:
        await start(True)
        while True:
            msg = await ws.receive_json()
            if "at" in msg:
                call.send({"at": int(msg["at"])})
            elif "say" in msg:
                if paused:
                    paused = False
                    await resume()
                s = msg["say"]
                pauses, cues = list(s.get("pauses") or []), list(s.get("cues") or [])
                kept = [(t, float(pauses[i]) if i < len(pauses) else 0.0, str(cues[i]) if i < len(cues) else "")
                        for i, t in enumerate(s.get("segments", [])) if t.strip()]
                asyncio.create_task(say(str(s["id"]), [t for t, _, _ in kept], [min(3.0, max(0.0, p)) for _, p, _ in kept],
                                        [c for _, _, c in kept], s.get("voice", "default"), s.get("acting") or ""))
            elif "cut" in msg:
                cut.add(str(msg["cut"]))
                call.send({"cut": True})
            elif "pause" in msg and not paused:
                paused = True
                call.stop()
            elif "resume" in msg and (paused or call.done.is_set()):
                paused = False
                await resume()
    except WebSocketDisconnect:
        pass
    finally:
        if call:
            call.stop()
        sender.cancel()
        flashhead.closed(preset)


def _face(persona: str) -> bytes:
    """The photo the video animates (the video_face, else the photo), as bytes; b"" for the service's default face."""
    p = personas_now().get(persona)
    path = persona_book.local_file(p.face()) if p else None
    return path.read_bytes() if path and path.is_file() else b""


def _silence(seconds: float, rate: int = 24000) -> bytes:
    """That long a quiet WAV."""
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(2 * int(rate * seconds)))
    return out.getvalue()


def _after_silence(clip: bytes, seconds: float) -> bytes:
    """A WAV clip with that long a quiet before it."""
    with wave.open(io.BytesIO(clip)) as r:
        params, frames = r.getparams(), r.readframes(r.getnframes())
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams(params)
        w.writeframes(bytes(int(params.framerate * seconds) * params.sampwidth * params.nchannels) + frames)
    return out.getvalue()


async def _clip(inp: SpeechIn) -> Clip:
    text = inp.text.strip()
    if not text:
        raise HTTPException(400, "empty text")
    try:
        return await tts.clip(text, inp.voice, inp.acting)
    except TtsError as e:
        raise HTTPException(502, str(e)) from e


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/app/")


class Revalidated(StaticFiles):
    """Files the browser checks for changes on every load (a 304 when unchanged): without it, Chrome kept serving
    an edited module from its cache."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/app", Revalidated(directory=ROOT / "frontend", html=True), name="app")
app.mount("/assets", StaticFiles(directory=ROOT / "assets"), name="assets")
# only this folder of your private one: never personas.json or secrets
if (PRIVATE / "photos").is_dir():
    app.mount("/yours/photos", StaticFiles(directory=PRIVATE / "photos"), name="yours-photos")
