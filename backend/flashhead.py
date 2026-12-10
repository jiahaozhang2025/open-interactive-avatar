"""The video avatar: FlashHead Pro, a talking-head video model on a Modal GPU
(tools/talkinghead_modal/flashhead_stream.py, deployed as the Modal app "flashhead-stream").

The page gets one continuous video while it is open (/api/video/live): the model runs on a timeline of silence, so
the avatar keeps moving between replies, and each reply's voice is written into that timeline at the next chunk. The
model reports the frame a line starts on, and the page starts the voice on that frame, so voice and face can't drift
apart. Frames are 512x512 JPEG at 25 fps, generated about 1.5 s ahead of what the page shows.

Modal bills a container by the second while it is up, generating or not, so the live video costs no more than the
GPU sitting idle. It runs while the conversation does: the page pauses it when the tab is hidden or nobody has
written for a while, and the container shuts down 5 min after the last call, or 1 min after the page closes.
  best      full decoder, H100              ~0.85 s per 1.12 s chunk   ~$3.95/hr
  balanced  tiny decoder, H100              ~0.4 s                     ~$3.95/hr
  fast      tiny decoder, 2 steps, L40S     ~0.7 s                     ~$1.95/hr
A cold container takes about a minute to start. With cloud.llm's provider "modal", the H100 presets also serve the
chat model, which is up about 2.5 minutes after the video; the bridge asks it through llm_endpoint().

Test a preset end to end:  python -m backend.flashhead [best|balanced|fast]
"""
from __future__ import annotations

import io
import queue
import re
import threading
import time
import wave
from math import gcd
from pathlib import Path
from typing import Callable

import numpy as np

APP_NAME, CLASS_NAME = "flashhead-stream", "ProStream"
FPS = 25
MODEL_RATE = 16000              # the model hears 16 kHz; the page plays the clips as they are
PRESETS = {   # keep in sync with PRESETS in tools/talkinghead_modal/flashhead_stream.py
    "best": {"gpu": "H100", "params": {"vae": "wan", "steps": 4, "attn": "sage"}},
    # balanced: Wan's VAE decoder, but the tiny one for chunks made while Chatterbox voices a line
    "balanced": {"gpu": "H100", "params": {"vae": "tae", "steps": 4, "attn": "sage"}},
    "fast": {"gpu": "L40S", "params": {"vae": "tae", "steps": 2, "attn": "fa2"}},
}
CHAT_GPUS = {"H100"}            # room for the chat model (~40 GB) beside the video and voice (~19 GB); not the L40S
SCALEDOWN_S = 300               # the container's scaledown_window
RELEASE_AFTER_S = 60            # a closed page's container is shut down after this, unless a page comes back

# The character's voice in the container (Chatterbox) is cloned from its local voice reading this, so it sounds the
# same in a video call.
REFERENCE_TEXT = ("Hi, it's me again. I was just thinking about that little cafe by the river. "
                  "Do you want to go there this weekend? I'll even let you pick the cake, I promise.")
# How strongly each mood word (llm.ACTING_HINT's, by its start) is felt
MOOD_STRENGTH = {"furious": 0.9, "angr": 0.7, "annoy": 0.4, "sad": 0.7, "worri": 0.5, "nervous": 0.4,
                 "delight": 0.77, "excit": 0.75, "happ": 0.7, "flirt": 0.7, "teas": 0.63, "surpris": 0.56,
                 "playful": 0.45, "welcom": 0.39, "warm": 0.34, "shy": 0.3, "curious": 0.17, "thought": 0.0, "calm": 0.0}


# How strongly what the character does (a narration in asterisks, "*giggles*") is felt in the words after it, by the
# start of its words (English) or anywhere in it (Chinese); the strongest one counts. Unknown actions (*sits down*) say nothing.
ACTION_STRENGTH = [
    (r"sob|cr(y|ies)|tear|sniff", 0.8), (r"giggl|laugh|chuckl|snicker|beam", 0.65), (r"gasp|squeal|jump|bounc", 0.7),
    (r"sigh|frown|pout|sulk|droop|slump", 0.55), (r"huff|scoff|glar|roll|snap|groan", 0.5),
    (r"smirk|wink|grin|nudg|pok|tickl", 0.6), (r"blush|fidget|bit(e|es)|stammer|flust|look(s)? away", 0.35),
    (r"smil|hug|cuddl|lean|nuzzl", 0.4), (r"whisper|murmur|soft|gentl|quiet", 0.15),
    (r"哭|泪|抽泣", 0.8), (r"大笑|哈哈|咯咯|笑出", 0.65), (r"惊|跳", 0.7), (r"叹|撅|噘|委屈|低头", 0.55),
    (r"哼|白眼|瞪", 0.5), (r"坏笑|眨眼|戳", 0.6), (r"脸红|害羞|扭捏", 0.35), (r"笑|抱|靠", 0.4), (r"轻声|小声|温柔", 0.15),
]


def delivery(acting: str, cue: str = "") -> tuple[float, float]:
    """(exaggeration, cfg_weight) for Chatterbox from the reply's mood: more exaggeration the stronger the feeling,
    and cfg_weight 0.3 for an emotional line, as Resemble suggests. cue: what the character does before these words
    (a narration); when it says how the character feels, it sets the feeling instead."""
    words = re.findall(r"[a-z]+", acting.lower())
    top = max((s for w in words for stem, s in MOOD_STRENGTH.items() if w.startswith(stem)), default=0.0)
    cue = cue.lower()
    acted = [s for pattern, s in ACTION_STRENGTH if re.search(rf"\b(?:{pattern})" if cue.isascii() else pattern, cue)]
    if acted:
        top = max(acted)
    return float(np.clip(0.45 + 0.6 * top, 0.35, 1.25)), (0.3 if top >= 0.25 else 0.5)


def language_of(text: str) -> str:
    return "zh" if re.search(r"[一-鿿]", text) else "en"


def model_pcm(clip: bytes) -> np.ndarray:
    """A voice clip (WAV, or any format librosa reads) as the model hears it: 16 kHz mono int16."""
    if clip[:4] == b"RIFF":
        with wave.open(io.BytesIO(clip)) as w:
            rate, channels = w.getframerate(), w.getnchannels()
            pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        pcm = pcm.reshape(-1, channels).mean(1)
    else:
        import librosa
        pcm, rate = librosa.load(io.BytesIO(clip), sr=None, mono=True)
    from scipy.signal import resample_poly
    g = gcd(MODEL_RATE, int(rate))
    pcm = resample_poly(pcm, MODEL_RATE // g, int(rate) // g)
    return (np.clip(pcm, -1, 1) * 32767).astype(np.int16)


class LiveCall:
    """One live() call on Modal: messages go to it through an ephemeral queue, its events go to emit() from a
    worker thread. It ends when told to stop, or by itself when the page stops reporting or goes quiet."""

    def __init__(self, service, face: bytes, reset: bool, emit: Callable[[dict], None]):
        self._outbox: queue.Queue = queue.Queue()
        self.done = threading.Event()
        self.references: dict = {}             # voice -> the task sending its reference clip to this call
        threading.Thread(target=self._run, args=(service, face, reset, emit), daemon=True).start()

    def send(self, msg: dict) -> None:
        self._outbox.put(msg)

    def stop(self) -> None:
        self.send({"stop": True})

    def _run(self, service, face, reset, emit):
        import modal
        try:
            with modal.Queue.ephemeral() as inbox:
                threading.Thread(target=self._forward, args=(inbox,), daemon=True).start()
                for event in service.live.remote_gen(inbox, face=face, reset=reset):
                    emit(event)
        except Exception as e:
            print(f"[flashhead] live call failed: {e!r}")
            emit({"type": "error", "error": f"video avatar failed: {e}"})
        finally:
            self.done.set()
            self._outbox.put(None)
            emit({"type": "end", "reason": "stopped"})

    def _forward(self, inbox):
        """Outbox to the Modal queue, in order, one call per batch; only the latest playhead of a batch is sent."""
        while not self.done.is_set():
            batch = [self._outbox.get()]
            while not self._outbox.empty():
                batch.append(self._outbox.get())
            if None in batch:
                return
            at = [m for m in batch if "at" in m]
            batch = [m for m in batch if "at" not in m] + at[-1:]
            try:
                inbox.put_many(batch)
            except Exception as e:      # the call has ended and its queue with it
                print(f"[flashhead] queue: {e!r}")
                return


class FlashHead:
    def __init__(self, llm: str = ""):
        self.llm = llm                          # the chat model in the container (a Hugging Face repo), if any
        self._llm: dict[str, dict] = {}         # preset -> its container's chat model {url, key, model}, once up
        self._last = ""
        self._services: dict = {}
        self._calls: dict[str, LiveCall] = {}
        self._pages: dict[str, int] = {}        # pages connected, paused or not
        self._ended: dict[str, float] = {}
        self._started: dict[str, float] = {}    # when its last call started (a call may end long after: stopped
                                                # during a cold start, it ends once the container is up)
        self._starting: set[str] = set()
        self._lock = threading.Lock()

    def _service(self, preset: str):
        import modal
        with self._lock:
            if preset not in self._services:
                p = PRESETS[preset]
                cls = modal.Cls.from_name(APP_NAME, CLASS_NAME).with_options(gpu=p["gpu"])
                chat = {"llm": self.llm} if self.llm and p["gpu"] in CHAT_GPUS else {}
                self._services[preset] = cls(**p["params"], **chat)
            return self._services[preset]

    def set_llm(self, llm: str) -> None:
        """Another chat model for the container (personas.json changed): a preset's next container gets it, once
        no call is running on the one it has."""
        if llm == self.llm:
            return
        self.llm = llm
        with self._lock:
            for preset in list(self._services):
                if preset not in self._calls or self._calls[preset].done.is_set():
                    del self._services[preset]

    def state(self, preset: str) -> str:
        """live, starting, warm (a container is probably still up) or cold."""
        call = self._calls.get(preset)
        if call and not call.done.is_set():
            return "starting" if preset in self._starting else "live"
        return "warm" if time.time() - self._ended.get(preset, 0) < SCALEDOWN_S else "cold"

    def start(self, preset: str, reset: bool, emit: Callable[[dict], None], face: bytes = b"") -> LiveCall:
        """Starts the live video of that photo (b"": the service's default face), one at a time: a running one is
        stopped first, so it never needs a second GPU. The container switches faces when the photo changes."""
        for running in list(self._calls.values()):
            running.stop()
            running.done.wait(5)
        self._starting.add(preset)
        self._started[preset] = time.time()
        self._last = preset

        def on_event(event):
            if event["type"] == "llm":          # for the bridge only: it holds the key
                print(f"[flashhead] {preset}: chat model up ({event['model']})")
                self._llm[preset] = {k: event[k] for k in ("url", "key", "model")}
                return
            if event["type"] in ("live", "end", "error"):
                self._starting.discard(preset)
                detail = event.get("reason") or event.get("error") or event.get("gpu", "")
                print(f"[flashhead] {preset}: {event['type']} {detail}".rstrip())
            if event["type"] in ("end", "error"):
                self._ended[preset] = time.time()
            if event["type"] == "live":         # maybe a new container: its model, once up, follows this event
                self._llm.pop(preset, None)
            emit(event)

        call = self._calls[preset] = LiveCall(self._service(preset), face, reset, on_event)
        return call

    def llm_endpoint(self) -> dict | None:
        """The chat model in the container of the video shown last, while that container is up."""
        if self._last and self.state(self._last) != "cold":
            return self._llm.get(self._last)
        return None

    def opened(self, preset: str) -> None:
        self._pages[preset] = self._pages.get(preset, 0) + 1

    def closed(self, preset: str) -> None:
        """A page has gone: shut its container down in a minute, unless a page has it open by then."""
        self._pages[preset] -= 1

        def release():
            if self._pages[preset] <= 0:
                self.release(preset)
        timer = threading.Timer(RELEASE_AFTER_S, release)
        timer.daemon = True
        timer.start()

    def release(self, preset: str, wait: bool = True) -> None:
        """Shut its container down now rather than at the end of its scaledown window, if it is probably still up:
        it last started or ended a call within that window. (When it is surely gone, asking would start one.)"""
        last = max(self._ended.get(preset, 0), self._started.get(preset, 0))
        if time.time() - last > SCALEDOWN_S - 30:
            return
        try:
            method = self._service(preset).release
            method.remote() if wait else method.spawn()     # (spawn: queued on Modal, for a container still starting)
            self._ended.pop(preset, None)
            self._started.pop(preset, None)
            self._llm.pop(preset, None)
            print(f"[flashhead] {preset}: container released")
        except Exception as e:
            print(f"[flashhead] release failed: {e!r}")

    def shutdown(self) -> None:
        """The bridge is stopping: end the calls and release the containers they used, as a closed page would,
        so none waits out its scaledown window."""
        for call in list(self._calls.values()):
            call.stop()
        for call in list(self._calls.values()):
            call.done.wait(5)
        for preset in list(self._started):
            self.release(preset, wait=False)


if __name__ == "__main__":
    # A page's view of the live video: the playhead advances in real time over the frames that have arrived, with
    # lines said into it. Writes staging/talkinghead-test/live_<preset>.mp4 with each line's voice placed on the
    # frame the model named, and prints how long lines took and how long the playhead waited for frames.
    # --face <photo> picks the face (staging/talkinghead-test/face_512.png by default), --voice <name> the bridge
    # voice the reference clip is read in ("default").
    #   python -m backend.flashhead best                the same recorded line twice, voiced here
    #   python -m backend.flashhead best --chatterbox   three lines with moods, voiced in the container (needs the
    #                                                   bridge on :8001 for the reference clip)
    #   python -m backend.flashhead balanced --chat     four messages answered by the chat model in the container
    #                                                   (config.json's cloud.llm) once it is up, voiced there (:8001 too)
    import asyncio
    import dataclasses
    import json
    import subprocess
    import sys
    import urllib.request
    import httpx
    from .config import CONFIG, ROOT, section
    from .llm import Llm, LlmSettings, VideoLlm
    from .text_split import chunk_segments

    preset = next((a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--")
                   and sys.argv[i - 1] not in ("--face", "--voice")), "best")
    chat = "--chat" in sys.argv
    here = "--chatterbox" not in sys.argv and not chat
    test = ROOT / "staging" / "talkinghead-test"
    out = test / f"live_{preset}"
    out.mkdir(exist_ok=True)
    recorded = model_pcm((test / "line.mp3").read_bytes())
    if here:
        script = [(2.0, "line", None), (12.0, "line again", None), (24.0, None, None)]
    elif chat:              # seconds after the chat model is up
        script = [(2.0, "sorry", "I'm so sorry, I forgot your birthday again."),
                  (14.0, "cake", "But look, I got you a strawberry cake!"),
                  (26.0, "chinese", "你今天过得怎么样？"),
                  (38.0, "joke", "Come on, tell me a joke."), (52.0, None, None)]
    else:
        script = [(2.0, "angry", "I can't believe you forgot my birthday again! Seriously?"),
                  (11.0, "delighted", "Wait, you got me a cake? That's so sweet of you!"),
                  (20.0, "teasing", "你居然用中文问？是不是怕我听不懂才特意准备的？不过看在草莓蛋糕的份上，我就原谅你啦。"),
                  (36.0, None, None)]
    local = section(LlmSettings, "llm")
    cloud = dataclasses.replace(local, **CONFIG.get("cloud", {}).get("llm", {}))
    events: queue.Queue = queue.Queue()
    def arg(name, default):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv[:-1] else default
    face = Path(arg("--face", str(test / "face_512.png"))).read_bytes()
    fh = FlashHead(cloud.model if chat else "")
    t0 = time.time()
    call = fh.start(preset, True, events.put, face)
    if not here:
        req = urllib.request.Request("http://127.0.0.1:8001/api/tts", json.dumps({"text": REFERENCE_TEXT, "voice": arg("--voice", "default")}).encode(),
                                     {"Content-Type": "application/json"})
        call.send({"reference": urllib.request.urlopen(req).read(), "voice": "test"})
    frames, lines, playhead, t_play, report = {}, {}, 0.0, None, {"preset": preset, "voice": "kokoro" if here else "chatterbox"}
    history: list[dict] = []

    def speak(name, text, acting):
        exaggeration, cfg = delivery(acting)
        lines[name].update(exaggeration=round(exaggeration, 2), voice_sent=time.time())
        segments = chunk_segments(text, 48)
        for part, segment in enumerate(segments):
            call.send({"speak": segment, "voice": "test", "language": language_of(segment), "exaggeration": exaggeration,
                       "cfg": cfg, "id": name, "part": part, "last": part == len(segments) - 1, "stream": True})

    def ask(name, text):
        async def reply():
            async with httpx.AsyncClient() as client:
                return await VideoLlm(cloud, client, fh.llm_endpoint, Llm(local, client)).reply(text, history, acting=True)
        t = time.time()
        r = asyncio.run(reply())
        lines[name].update(asked=text, reply=r.text, mood=r.acting, engine=r.engine, llm_s=round(time.time() - t, 2))
        history.extend([{"role": "user", "content": text}, {"role": "assistant", "content": r.text}])
        speak(name, r.text, r.acting)

    t_chat, held_before_chat, chunks_before_chat = None, 0.0, 0
    chunks, held = [], 0.0             # (arrival, gen_s, jpeg_s) per chunk; seconds the playhead waited for a frame
    tick = time.time()
    while not call.done.is_set() or not events.empty():
        try:
            ev = events.get(timeout=0.04)
        except queue.Empty:
            ev = None
        if ev and ev["type"] == "live":
            report["cold_start_s"] = round(time.time() - t0, 1)
        if ev and ev["type"] == "frames":
            frames.update({ev["start"] + k: f for k, f in enumerate(ev["frames"])})
            t_play = t_play or time.time()
            chunks.append((time.time(), ev.get("gen_s"), ev.get("jpeg_s")))
        if ev and ev["type"] == "line":
            spec = lines[ev["id"]]
            if not ev.get("part"):
                spec.update(frame=ev["frame"], voiced_in_s=round(time.time() - spec.get("voice_sent", spec["sent"]), 2),
                            starts_in_s=round((ev["frame"] - playhead) / FPS, 2))
            spec.setdefault("parts", []).append((ev["frame"], model_pcm(ev["audio"]) if "audio" in ev else recorded))
            spec["frames"] = ev["frame"] + ev["frames"] - spec["frame"]
        if ev and ev["type"] == "error":
            print("error:", ev)
        if t_play is None:
            tick = time.time()
            continue
        now = time.time()
        nxt = playhead + (now - tick) * FPS
        if int(nxt) in frames:
            playhead = nxt
        else:                                                       # hold on a missing frame, as the page does
            held += now - tick
        tick = now
        call.send({"at": int(playhead)})
        if chat and t_chat is None and fh.llm_endpoint():
            t_chat, held_before_chat, chunks_before_chat = now, held, len(chunks)
            report["llm_up_s"] = round(now - t0, 1)
        if chat and t_chat is None and now - t0 > 900 and script:
            print("the chat model didn't come up in 15 min")
            script = []
            call.stop()
        base = t_chat if chat else t_play
        while script and base and now - base >= script[0][0]:
            _, name, text = script.pop(0)
            if name is None:
                call.stop()
                continue
            lines[name] = {"sent": time.time()}
            if here:
                call.send({"say": recorded.tobytes(), "id": name, "part": 0})
            elif chat:
                threading.Thread(target=ask, args=(name, text), daemon=True).start()
            else:
                lines[name]["text"] = text
                speak(name, text, name)
    n = max(frames) + 1
    report["frames"], report["missing"] = n, [k for k in range(n) if k not in frames][:10]
    gaps = sorted(b[0] - a[0] for a, b in zip(chunks[1:], chunks[2:]))   # after the first two (catching up)
    report["chunk_every_s"] = round(gaps[len(gaps) // 2], 3) if gaps else None
    report["gen_s"] = sorted(c[1] for c in chunks if c[1])[len(chunks) // 2]
    report["held_s"] = round(held, 2)
    if t_chat:
        talk = sorted(c[1] for c in chunks[chunks_before_chat:] if c[1])
        report["while_chatting"] = {"held_s": round(held - held_before_chat, 2),
                                    "gen_s_median_worst": [talk[len(talk) // 2], talk[-1]] if talk else None}
    voice = np.zeros(n * MODEL_RATE // FPS, np.int16)
    for spec in lines.values():
        parts = spec.pop("parts", [])
        spec["clips"] = len(parts)
        if len(parts) > 1:      # silence between one clip's end and the next one's start, when the next was late
            spec["gaps_s"] = [round((b - a) / FPS - len(pcm) / MODEL_RATE, 2) for (a, pcm), (b, _) in zip(parts, parts[1:])]
        for frame, pcm in parts:
            at = frame * MODEL_RATE // FPS
            voice[at:at + len(pcm)] = pcm[:max(0, len(voice) - at)]
        spec.pop("voice_sent", None)
    report["lines"] = lines
    print(json.dumps(report, indent=1, ensure_ascii=False))
    with wave.open(str(out / "voice.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(MODEL_RATE)
        w.writeframes(voice.tobytes())
    for k in range(n):
        (out / f"{k:05d}.jpg").write_bytes(frames.get(k) or frames[max(j for j in frames if j < k)])
    name = f"live_{preset}{'' if here else '_chat' if chat else '_chatterbox'}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(out / "%05d.jpg"),
                    "-i", str(out / "voice.wav"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    str(test / name)], check=True)
    for f in out.iterdir():
        f.unlink()
    out.rmdir()
    print("wrote", test / name)
    fh._service(preset).release.remote()     # rather than paying for the 5 min scaledown
    print("container released")
