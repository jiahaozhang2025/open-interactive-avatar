"""Hands-free listening, all on this machine: the page streams the mic (16 kHz mono int16) to /api/listen, Silero
VAD hears where speech starts and stops, and faster-whisper transcribes each utterance: large-v3-turbo on the GPU,
or a smaller model on the CPU if CUDA can't load.

While the character is speaking the bar for "someone started talking" is higher (more speech, more certain), so its
own voice leaking from the speakers past the browser's echo cancellation doesn't cut it off.
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

RATE = 16000
WINDOW = 512                    # Silero's window at 16 kHz: 32 ms
CONTEXT = 64                    # samples of the window before, which the model sees with each one
# Whisper's prompt per language. Without one, Chinese sometimes comes out in traditional characters.
PROMPT = {"zh": "以下是普通话的句子。"}
# What Whisper makes up from a cough or a click (the subtitle credits and sign-offs of the videos it learnt from).
# large-v3-turbo's no-speech guess is always 0, so these are dropped by their words.
MADE_UP = re.compile(r"字幕|点赞|订阅|打赏|独播|明镜|YoYo|Television Series|Amara\.org|for watching|^\W*you\W*$", re.I)


@dataclass
class ListenSettings:
    # faster-whisper model. A 5-7 s line, English or Chinese, took 0.25 s with large-v3-turbo on this laptop's GPU
    # (about 1 GB of VRAM), word for word. On its CPU, base took 0.35 s and small 1.1 s, and both got words wrong,
    # base most of all in Chinese; large-v3-turbo took about 9 s.
    model: str = "large-v3-turbo"
    device: str = "cuda"        # or "cpu"
    cpu_model: str = "small"    # on the CPU when CUDA can't load
    language: str = "en"        # "zh", or "" to detect it each time (that doubles the time)
    threads: int = 12           # on the CPU
    start_ms: int = 250         # this much speech, within 1.6 times as long, starts an utterance...
    start_ms_while_speaking: int = 500  # ... or this much while the character is speaking
    end_ms: int = 700           # this much silence ends it
    max_s: int = 30


class Segmenter:
    """Cuts one mic stream into utterances. feed() returns events: ("speech", None) when someone starts talking,
    ("utterance", float32 audio) when they stop."""

    def __init__(self, vad, settings: ListenSettings):
        self.vad, self.s = vad, settings
        self.speaking = False       # the character is speaking: harder to start
        self._h = np.zeros((1, 1, 128), np.float32)
        self._c = np.zeros((1, 1, 128), np.float32)
        self._context = np.zeros(CONTEXT, np.float32)
        self._pending = np.zeros(0, np.float32)
        # the audio from before speech was noticed (as long as noticing can take), so its first word is kept
        self._before = deque(maxlen=int(settings.start_ms_while_speaking * 1.6 * RATE / WINDOW / 1000) + 2)
        self._recent = deque(maxlen=64)     # whether each recent window sounded like speech
        self._speech: list[np.ndarray] = []
        self._silent = 0

    def _prob(self, window: np.ndarray) -> float:
        x = np.concatenate([self._context, window])[None]
        self._context = window[-CONTEXT:]
        out, self._h, self._c = self.vad.run(None, {"input": x, "h": self._h, "c": self._c})
        return float(out.ravel()[0])

    def feed(self, pcm16: bytes) -> list[tuple[str, np.ndarray | None]]:
        ms = lambda n: n * WINDOW * 1000 // RATE                                   # noqa: E731
        need = (self.s.start_ms_while_speaking if self.speaking else self.s.start_ms) * RATE // WINDOW // 1000
        self._pending = np.concatenate([self._pending, np.frombuffer(pcm16, "<i2").astype(np.float32) / 32768])
        events = []
        while len(self._pending) >= WINDOW:
            window, self._pending = self._pending[:WINDOW], self._pending[WINDOW:]
            p = self._prob(window)
            if not self._speech:
                self._before.append(window)
                self._recent.append(p > 0.5)
                # enough speech lately, gaps between words allowed
                if sum(list(self._recent)[-int(need * 1.6):]) >= need:
                    self._speech, self._silent = list(self._before), 0
                    events.append(("speech", None))
            else:
                self._speech.append(window)
                self._silent = 0 if p > 0.35 else self._silent + 1
                if ms(self._silent) >= self.s.end_ms or ms(len(self._speech)) >= self.s.max_s * 1000:
                    events.append(("utterance", np.concatenate(self._speech)))
                    self._speech = []
                    self._before.clear()
                    self._recent.clear()
        return events


class Ear:
    """The VAD and Whisper models, loaded on the first connection (Whisper takes a few seconds)."""

    def __init__(self, settings: ListenSettings):
        self.settings = settings
        self.vad = None
        self.whisper = None
        self.beam = 1
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self.whisper:
                return
            import onnxruntime
            import faster_whisper
            from faster_whisper import WhisperModel
            opts = onnxruntime.SessionOptions()
            opts.inter_op_num_threads = opts.intra_op_num_threads = 1
            opts.log_severity_level = 4
            path = os.path.join(os.path.dirname(faster_whisper.__file__), "assets", "silero_vad_v6.onnx")
            self.vad = onnxruntime.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
            t = time.time()
            s, model = self.settings, self.settings.model
            if s.device == "cuda":
                try:
                    import torch  # noqa: F401  (CUDA's cuBLAS and cuDNN, from PyTorch's wheel, for CTranslate2)
                    self.whisper = WhisperModel(model, device="cuda", compute_type="int8_float16")
                    self.beam = 5                                   # as fast as 1 on the GPU
                    self.transcribe(np.zeros(RATE, np.float32))     # the first run is slower, and loads cuBLAS
                except Exception as e:
                    print(f"[listen] Whisper {model} on the GPU failed ({e}); {s.cpu_model} on the CPU instead")
                    self.whisper, self.beam, model = None, 1, s.cpu_model
            if not self.whisper:
                self.whisper = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=s.threads)
                self.transcribe(np.zeros(RATE, np.float32))
            print(f"[listen] Whisper {model} loaded in {time.time() - t:.1f} s")

    def segmenter(self) -> Segmenter:
        return Segmenter(self.vad, self.settings)

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> str:
        """The words, or "" for a cough, a door or anything Whisper isn't sure is speech (or makes up). language:
        "en", "zh", or "" to detect it; the settings' by default."""
        language = self.settings.language if language is None else language
        segments, _ = self.whisper.transcribe(audio, language=language or None, beam_size=self.beam,
                                              initial_prompt=PROMPT.get(language), condition_on_previous_text=False,
                                              without_timestamps=True)
        return " ".join(s.text.strip() for s in segments
                        if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1) and not MADE_UP.search(s.text)).strip()
