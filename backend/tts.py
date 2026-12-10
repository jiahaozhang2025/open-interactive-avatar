"""Voice clips for the voice calls and the video avatar, which plays audio from the bridge: a
voice cloned from a reference clip by Qwen3-TTS on Modal (backend/cloud_voice.py; or VoxCPM2, or CosyVoice for
Chinese), or Kokoro on this machine's CPU, its v1.0 model for English and its Chinese model (v1.1-zh) for Chinese,
which also speaks a cloned voice's lines while its container starts. Clips are cached by engine, voice and text,
each under a tag of whose voice it is (cache/tts_<tag>_<key>.wav), so forget() can delete a character's.

A voice is a folder voices/<name>/ whose voice.json names it, for example {"kokoro_voice": "af_heart"} or, for
Chinese, {"kokoro_voice": "zf_001", "lang": "zh"}, with {"clone": {"reference", "text"}} for a cloned voice, or the
same given by add_voice (each persona's, from personas.json). Chinese text in an English Kokoro voice is said in
kokoro_zh_voice.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cloud_voice import CloudVoice, clone_of
from .personas import shown

CHINESE = re.compile(r"[一-鿿]")
OLD_CLIP = re.compile(r"tts_[0-9a-f]{16}\.")     # a clip cached before they were tagged by voice


def _tag(voice_name: str) -> str:
    """A voice's tag in the cache's file names (not the voice's name itself)."""
    return hashlib.sha256(f"voice|{voice_name}".encode("utf-8")).hexdigest()[:8]


@dataclass
class TtsSettings:
    kokoro_dir: str = "models/kokoro"   # kokoro-v1.0.onnx and voices-v1.0.bin, and for Chinese kokoro-v1.1-zh.onnx,
                                        # voices-v1.1-zh.bin and config-v1.1-zh.json; relative to the project
    kokoro_voice: str = "af_heart"
    kokoro_zh_voice: str = "zf_001"
    clone_engine: str = "qwen3"         # the model a cloned voice uses: qwen3, voxcpm2 or cosyvoice (Chinese only)
    kokoro_threads: int = 8             # Kokoro is slower with all 24 logical cores of this laptop than with 8
    cache_clips: int = 400              # newest clips kept in cache/


@dataclass
class Clip:
    path: Path
    mime: str
    stand_in: str = ""      # why a cloned voice's line is in its Kokoro voice instead ("" when it isn't):
                            # "starting" while its container starts, "missing <clip>", or what failed


class TtsError(RuntimeError):
    pass


class Tts:
    def __init__(self, settings: TtsSettings, root: Path, cloud: dict[str, CloudVoice] | None = None):
        self.settings = settings
        self.voices_dir = root / "voices"
        self.cache = root / "cache"
        self.cache.mkdir(exist_ok=True)
        self.kokoro_dir = root / settings.kokoro_dir
        self.kokoro = None
        self.kokoro_zh = None
        self.cloud = cloud or {}
        self._g2p_zh = None
        self._loading: asyncio.Task | None = None
        self._kokoro_turn = asyncio.Lock()   # one Kokoro clip at a time, in the order they were asked for
        self._added: dict[str, dict] = {}

    def add_voice(self, name: str, voice: dict) -> None:
        self._added[name] = voice

    def start(self) -> None:
        """Loads Kokoro's two models in the background (about 7 s each) and trims the cache."""
        self._prune_cache()
        self._loading = asyncio.create_task(asyncio.to_thread(self._load_kokoro))

    async def ready(self) -> None:
        """Once Kokoro's models are loaded."""
        if self._loading:
            await self._loading

    def _session(self, model: Path):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.settings.kokoro_threads
        session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        if dict((i.name, i.type) for i in session.get_inputs()).get("speed") == "tensor(float)":
            run = session.run           # kokoro-onnx 0.5 sends the newer exports' speed as int32; v1.1-zh wants float
            session.run = lambda names, inputs: run(names, {**inputs, "speed": np.asarray(inputs["speed"], np.float32)})
        return session

    def _load_kokoro(self) -> None:
        from kokoro_onnx import Kokoro
        d = self.kokoro_dir
        try:
            kokoro = Kokoro.from_session(self._session(d / "kokoro-v1.0.onnx"), str(d / "voices-v1.0.bin"))
            kokoro.create("Hi.", voice=self.settings.kokoro_voice, lang="en-us")   # the first run is slow
            self.kokoro = kokoro
            print("[tts] Kokoro loaded")
        except Exception as e:
            print(f"[tts] Kokoro failed to load from {d} ({e!r}): no English voice")
        try:
            from misaki import zh
            kokoro = Kokoro.from_session(self._session(d / "kokoro-v1.1-zh.onnx"), str(d / "voices-v1.1-zh.bin"),
                                         vocab_config=str(d / "config-v1.1-zh.json"))
            # English words in a Chinese line, by espeak as Kokoro says English
            self._g2p_zh = zh.ZHG2P(version="1.1", en_callable=lambda en: kokoro.tokenizer.phonemize(en, "en-us"))
            kokoro.create(self._g2p_zh("你好。")[0], voice=self.settings.kokoro_zh_voice, is_phonemes=True)
            self.kokoro_zh = kokoro
            print("[tts] Kokoro Chinese loaded")
        except Exception as e:
            print(f"[tts] Kokoro's Chinese model failed to load from {d} ({e!r}): no Chinese voice")

    def voices(self) -> list[dict]:
        if not self.voices_dir.exists():
            return []
        return [self.voice(d.name) for d in sorted(self.voices_dir.iterdir()) if d.is_dir()]

    def voice(self, name: str) -> dict:
        info: dict = {"name": name}
        if name in self._added:
            return {**info, **self._added[name]}
        path = self.voices_dir / Path(name).name / "voice.json"
        if path.exists():
            try:
                info.update(json.loads(path.read_text(encoding="utf-8")))
            except ValueError as e:
                print(f"[tts] {path}: {e}")
        return info

    def cloud_for(self, voice_name: str) -> tuple[CloudVoice, dict] | tuple[None, None]:
        """The container that voices it and its clip, or (None, None) for a voice that is only Kokoro's."""
        engine, spec = clone_of(self.voice(voice_name), self.settings.clone_engine)
        return (self.cloud[engine.name], spec) if engine and engine.name in self.cloud else (None, None)

    async def clip(self, text: str, voice_name: str, acting: str = "") -> Clip:
        """The line in that voice. acting: the reply's mood, for a model that can be told it."""
        if self._loading:
            await self._loading
        voice = self.voice(voice_name)
        chinese = voice.get("lang") == "zh" or bool(CHINESE.search(text))
        cloud, spec = self.cloud_for(voice_name)
        stand_in = ""
        if cloud:
            language = "zh" if CHINESE.search(text) else "en"
            how = cloud.engine.how(acting, language)
            path = self._path(cloud.engine.name, f"{cloud.voice_id(spec)}|{how}", text, "wav", voice_name)
            if path.exists():
                return Clip(path, "audio/wav")
            if language not in cloud.engine.languages:
                pass                        # (CosyVoice is Chinese only: English is Kokoro's by design)
            elif not (ref := cloud.root / spec["reference"]).is_file():
                stand_in = f"missing {shown(str(ref))}"     # no use starting a container without the clip
            else:
                wav = await cloud.clip(text, language, spec, how)
                if wav:
                    return self._keep(path, wav)
                stand_in = cloud.error or "starting"
        name = voice.get("kokoro_voice", self.settings.kokoro_voice)
        if chinese and voice.get("lang") != "zh":
            name = self.settings.kokoro_zh_voice
        clip = await self._kokoro_clip(text, name, voice, chinese, voice_name)
        return Clip(clip.path, clip.mime, stand_in)

    async def _kokoro_clip(self, text: str, name: str, voice: dict, chinese: bool, owner: str) -> Clip:
        kokoro = self.kokoro_zh if chinese else self.kokoro
        if kokoro is None:
            raise TtsError(f"no Kokoro {'Chinese ' if chinese else ''}model loaded (see the bridge's log)")
        path = self._path("kokoro", name, text, "wav", owner)
        if not path.exists():
            try:
                async with self._kokoro_turn:
                    audio, rate = await asyncio.to_thread(self._kokoro_audio, kokoro, text, name, voice, chinese)
            except Exception as e:
                raise TtsError(f"Kokoro failed: {e!r}") from e
            self._keep(path, _wav(audio, rate))
        return Clip(path, "audio/wav")

    def _kokoro_audio(self, kokoro, text: str, name: str, voice: dict, chinese: bool):
        speed = voice.get("kokoro_speed", 1.0)
        if chinese:
            return kokoro.create(self._g2p_zh(text)[0], voice=name, speed=speed, is_phonemes=True)
        return kokoro.create(text, voice=name, speed=speed, lang=voice.get("lang", "en-us"))

    def _path(self, engine: str, voice: str, text: str, ext: str, owner: str) -> Path:
        key = hashlib.sha256(f"{engine}|{voice}|{text}".encode("utf-8")).hexdigest()[:16]
        return self.cache / f"tts_{_tag(owner)}_{key}.{ext}"

    def forget(self, voice_names) -> int:
        """Deletes the cached clips of these voices (a persona's, when its chat is cleared), and any from before
        clips were tagged by voice, whose voice can't be told. Returns how many."""
        tags = {_tag(n) for n in voice_names}
        gone = 0
        for p in self.cache.glob("tts_*"):
            parts = p.name.split("_")
            if (len(parts) > 2 and parts[1] in tags) or OLD_CLIP.match(p.name):
                p.unlink(missing_ok=True)
                gone += 1
        return gone

    def _keep(self, path: Path, data: bytes) -> Clip:
        part = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.part")
        try:
            part.write_bytes(data)
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
        return Clip(path, "audio/wav")

    def _prune_cache(self) -> None:
        clips = sorted(self.cache.glob("tts_*"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in clips[self.settings.cache_clips:]:
            old.unlink(missing_ok=True)


def _wav(audio: np.ndarray, rate: int) -> bytes:
    import io
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return out.getvalue()
