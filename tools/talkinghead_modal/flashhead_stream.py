"""FlashHead Pro as a warm, streaming Modal service (+ benchmark entrypoints).

Service: loads Pro once per container, warms it up (torch.compile, cached on a Modal Volume so later
cold starts skip most of the compile), then streams JPEG frames chunk by chunk (25 fps, 512x512).
The bridge talks to it through backend/flashhead.py (presets: best / balanced / fast), using live(): one
continuous video on one audio timeline, silent between the lines the bridge writes into it. The same GPU also runs
the character's voice (Chatterbox, voice_worker.py) and, given a model in `llm`, their chat model (vLLM; class Chat).
stream() voices a single line (the benchmarks below).

Deploy:     python -m modal deploy tools/talkinghead_modal/flashhead_stream.py
Benchmark:  python -m modal run tools/talkinghead_modal/flashhead_stream.py::main --preset best --mode once
            (or --gpu/--attn/--vae/--steps by hand; attn: fa2 = FlashAttention-2, sage = SageAttention, built
            for H100 only, sdpa = PyTorch built-in). Writes staging/talkinghead-test/stream_*.json + .mp4.
Diagnose:   python -m modal run tools/talkinghead_modal/flashhead_stream.py::diag   (service vs official script)
"""
import json
import os
import time
from pathlib import Path

import modal
import numpy as np

HERE = Path(__file__).resolve().parent
# Modal re-imports this file inside the container (as /root/flashhead_stream.py), where the project tree
# doesn't exist; only resolve it locally.
PROJECT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
# The face the container warms up on (and shows when a page sends none): any square portrait, kept in your private
# folder (OPEN_AVATAR_PRIVATE, or private/ in the repo) as flashhead/default-face.png. Without one it warms
# up on a plain grey square, and the first real face pays a switch (a few seconds).
DEFAULT_FACE = Path(os.environ.get("OPEN_AVATAR_PRIVATE") or PROJECT / "private") / "flashhead" / "default-face.png"


def _default_face() -> bytes:
    """In the container: the default face baked in, or a plain grey 512x512 PNG."""
    face = Path("/root/face_default.png")
    if face.is_file():
        return face.read_bytes()
    import cv2
    return cv2.imencode(".png", np.full((512, 512, 3), 128, np.uint8))[1].tobytes()

app = modal.App("flashhead-stream")
cache = modal.Volume.from_name("flashhead-compile-cache", create_if_missing=True)
llm_cache = modal.Volume.from_name("avatar-llm", create_if_missing=True)
LLM_PORT = 8000

# App quality presets: GPU + ProStream parameters. Measured on one 8.6 s line, whole-line mode, warm container
# (each chunk is 1.12 s of video, so per-chunk time must stay under 1.12 s).
PRESETS = {
    "best": {"gpu": "H100", "params": {"vae": "wan", "steps": 4, "attn": "sage"}},       # 0.79 s/chunk, ~$3.95/hr
    # balanced: Wan's VAE, but the tiny one (TAEHV) for chunks made while Chatterbox voices a line (see _live_chunk)
    "balanced": {"gpu": "H100", "params": {"vae": "tae", "steps": 4, "attn": "sage"}},   # 0.43-0.79 s/chunk, ~$3.95/hr
    "fast": {"gpu": "L40S", "params": {"vae": "tae", "steps": 2, "attn": "fa2"}},        # ~0.67 s/chunk, ~$1.95/hr
}

# The live timeline, in video frames (25 fps). Each model window is 33 frames; its first 5 continue the previous
# window, so a chunk adds 28. Chunk i's window is frames [28i, 28i+33); its new frames are [0, 33) for the first
# chunk, then [28i+5, 28i+33).
SPF = 16000 // 25            # audio samples per frame (the model hears 16 kHz)
WINDOW, CARRY = 33, 5
STEP = WINDOW - CARRY
CONTEXT, LOOKAHEAD = 50, 25  # frames of audio heard before and after a window, for its audio features
AHEAD = 8                    # frames of a streaming line's audio wanted past a window before it is made
HEARTBEAT_S = 20             # live() ends when the page's playhead hasn't been heard from for this long
QUIET_S = 600                # ... or when no line was said for this long (the page pauses itself sooner)


class Timeline:
    """The live video's audio: silence, except for the lines written in. A line goes at the first frame not
    generated yet (or after the line before it), so the frame it starts on is known before its video exists."""

    def __init__(self):
        self.audio = np.zeros(0, np.float32)
        self.base = 0           # the frame audio[0] belongs to; audio no window needs any more is dropped
        self.chunk = 0          # the next chunk to generate
        self.speech_end = 0

    @property
    def next_new(self) -> int:
        """The first frame not generated yet."""
        return STEP * self.chunk + CARRY if self.chunk else 0

    def say(self, pcm: np.ndarray) -> tuple[int, int]:
        """Writes a line in; returns (its first frame, its length in frames)."""
        start, frames = max(self.next_new, self.speech_end), -(-len(pcm) // SPF)
        at = (start - self.base) * SPF
        if len(self.audio) < at + len(pcm):
            self.audio = np.pad(self.audio, (0, at + len(pcm) - len(self.audio)))
        self.audio[at:at + len(pcm)] = pcm
        self.speech_end = start + frames
        return start, frames

    def cut(self) -> int:
        """Silences everything not generated yet; returns the frame from which the video is silent."""
        frame = self.next_new
        self.audio[max(0, (frame - self.base) * SPF):] = 0
        self.speech_end = min(self.speech_end, frame)
        return frame

    def window(self) -> tuple[np.ndarray, int]:
        """The next chunk's audio with its context and lookahead, and where its window starts within it."""
        w = STEP * self.chunk
        a, b = max(0, w - CONTEXT), w + WINDOW + LOOKAHEAD
        pcm = self.audio[(a - self.base) * SPF:(b - self.base) * SPF]
        # + half a frame, so the model's int(seconds x fps) rounds to exactly b - a frames
        return np.pad(pcm, (0, (b - a) * SPF + SPF // 2 - len(pcm))), w - a

    def advance(self) -> None:
        self.chunk += 1
        keep = STEP * self.chunk - CONTEXT
        if keep - self.base > 250:
            self.audio = self.audio[(keep - self.base) * SPF:]
            self.base = keep

image = (
    # same layers as modal_flashhead.py, so Modal reuses the cached build
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.10")
    .run_commands("rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia*.list")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .env({"CC": "gcc", "CXX": "g++"})
    .pip_install("torch==2.7.1", "torchvision==0.22.1", index_url="https://download.pytorch.org/whl/cu128")
    .run_commands("git clone https://github.com/Soul-AILab/SoulX-FlashHead.git /root/fh",
                  "cd /root/fh && grep -v '^nvidia-nccl' requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt")
    .run_commands(
        "ABI=$(python -c 'import torch;print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())') && "
        "pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.0.post2/"
        "flash_attn-2.8.0.post2+cu12torch2.7cxx11abi${ABI}-cp310-cp310-linux_x86_64.whl")
    .run_commands(
        "cd /root/fh && huggingface-cli download Soul-AILab/SoulX-FlashHead-1_3B --local-dir models/SoulX-FlashHead-1_3B"
        " && huggingface-cli download facebook/wav2vec2-base-960h --local-dir models/wav2vec2-base-960h")
    # SageAttention 2.x is source-only (PyPI stops at 1.0.6); it compiles CUDA kernels for the GPU present
    # at build time (H100 = sm90)
    .run_commands("pip install wheel ninja packaging && git clone https://github.com/thu-ml/SageAttention /tmp/sage"
                  " && cd /tmp/sage && MAX_JOBS=16 pip install . --no-build-isolation", gpu="H100")
    # speed-up experiments: tiny Wan 2.1 decoder (TAEHV taew2_1) and FP8 weights/activations (torchao)
    .run_commands("git clone https://github.com/madebyollin/taehv /root/taehv && cd /root/taehv"
                  " && git checkout 011dfc2112197741c540e0bdd5b7b67bcc930771",
                  "pip install torchao==0.11.0")
    # the character's voice: Chatterbox Multilingual in its own Python (voice_worker.py; it pins torch 2.6 and transformers 5),
    # weights baked into the image so a cold start doesn't download them
    .run_commands("python -m venv /opt/voice",
                  "/opt/voice/bin/pip install -U pip",
                  "/opt/voice/bin/pip install torch==2.6.0 torchaudio==2.6.0 chatterbox-tts==0.1.7",   # PyPI's: CUDA 12.4
                  "/opt/voice/bin/python -c \"from chatterbox.mtl_tts import ChatterboxMultilingualTTS as M; "
                  "M.from_pretrained('cpu')\"")
    # the character's chat model: vLLM in its own Python too (it needs Python 3.11+ and its own torch; PyPI's build is for
    # CUDA 13, which Modal's driver supports); weights on llm_cache. download-kernels: FlashInfer's prebuilt
    # kernels, which it would otherwise compile at every start with this image's nvcc (12.8, too old for them)
    .run_commands("pip install uv",
                  "uv venv --seed --python 3.12 /opt/llm",
                  "uv pip install --python /opt/llm/bin/python vllm==0.32.0 --torch-backend=cu130")
    .run_commands("PATH=/opt/llm/bin:$PATH vllm download-kernels", gpu="H100")    # it asks the GPU which ones
    # the streamed voice's decoder: Chatterbox Turbo's distilled one (voice_worker.py)
    .run_commands("/opt/voice/bin/python -c \"from huggingface_hub import hf_hub_download as d; "
                  "d('ResembleAI/chatterbox-turbo', 's3gen_meanflow.safetensors')\"")
    .env({"TORCHINDUCTOR_CACHE_DIR": "/cache/inductor", "TRITON_CACHE_DIR": "/cache/triton",
          "TORCHINDUCTOR_FX_GRAPH_CACHE": "1", "TORCHINDUCTOR_AUTOGRAD_CACHE": "1"})
    .add_local_file(HERE / "voice_worker.py", "/root/voice_worker.py")
)
if DEFAULT_FACE.is_file():
    image = image.add_local_file(DEFAULT_FACE, "/root/face_default.png")


class Voice:
    """The character's voice (voice_worker.py), started with the container in its own Python on the same GPU."""

    def __init__(self):
        import threading
        self._lock = threading.Lock()
        self._port = 6123
        self._spawn()

    def _spawn(self):
        """Starts a worker (again, if the last one died: a CUDA error leaves a process unable to use the GPU)."""
        import secrets
        import subprocess
        import threading
        self._key, self._port, self._conn = secrets.token_hex(16), self._port + 1, None
        self.ready = threading.Event()
        proc = subprocess.Popen(["/opt/voice/bin/python", "/root/voice_worker.py", str(self._port), self._key],
                                stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._start, args=(proc, self.ready), daemon=True).start()

    def _start(self, proc, ready):
        from multiprocessing.connection import Client
        for line in proc.stdout:                    # keep reading, so the pipe never fills
            print("[voice]", line.rstrip())
            if line.strip() == "voice worker ready" and not ready.is_set():
                self._conn = Client(("127.0.0.1", self._port), authkey=self._key.encode())
                self._conn.send({"text": "Hi.", "language": "en"})    # the first line otherwise takes longer
                self._conn.recv()
                self._conn.send({"text": "Hi.", "language": "en", "stream": True})
                while self._conn.recv()[0] == "piece":
                    pass
                ready.set()

    def _ask(self, req):
        if not self.ready.wait(300):
            raise RuntimeError("the voice worker didn't start")
        with self._lock:
            try:
                self._conn.send(req)
                out = self._conn.recv()
            except (EOFError, OSError) as e:
                self._spawn()
                raise RuntimeError(f"the voice worker stopped ({e!r}); starting another") from e
            if out[0] == "error" and "CUDA error" in out[1]:
                self._spawn()                       # it has exited
        if out[0] == "error":
            raise RuntimeError(out[1])
        return out

    def prepare(self, reference: bytes) -> None:
        """Learns the voice's timbre from the clip (about 2 s the first time, then remembered)."""
        self._ask({"reference": reference})

    def stream(self, text: str, language="en", exaggeration=0.5, cfg=0.5, **options):
        """Yields (16-bit mono PCM, its sample rate, whether it is the last) as the line is voiced, in pieces of
        about a second and more, in the last timbre prepared. options: the worker's stream settings, for tests."""
        if not self.ready.wait(300):
            raise RuntimeError("the voice worker didn't start")
        with self._lock:
            t0, first = time.time(), None
            try:
                self._conn.send({"text": text, "language": language, "exaggeration": exaggeration, "cfg": cfg,
                                 "stream": True, **options})
                while (out := self._conn.recv())[0] == "piece":
                    first = first or time.time() - t0
                    yield out[1:]
            except (EOFError, OSError) as e:
                self._spawn()
                raise RuntimeError(f"the voice worker stopped ({e!r}); starting another") from e
            if out[0] == "error":
                if "CUDA error" in out[1]:
                    self._spawn()                   # it has exited
                raise RuntimeError(out[1])
            d = out[1]
            if d.get("pieces"):
                print(f"[voice] {len(text)} characters: first piece in {first:.2f} s ({d['pieces'][0]['at_s']:.2f} in "
                      f"the worker), {d['tokens'] / 25:.1f} s of speech in {d['total_s']:.2f} s, decoding "
                      f"{sum(p['decode_s'] for p in d['pieces']):.2f} s", flush=True)

    def speak(self, text: str, reference: bytes, language="en", exaggeration=0.5, cfg=0.5) -> tuple[bytes, int]:
        """(16-bit mono PCM, its sample rate) in the timbre of the reference clip."""
        if reference:
            self.prepare(reference)
        return self._ask({"text": text, "language": language, "exaggeration": exaggeration, "cfg": cfg})


class Chat:
    """The character's chat model (vLLM in /opt/llm), started with the container on the same GPU. The bridge asks it directly
    (OpenAI's chat API) through a tunnel to this container, with a key made for this container; live() hands both
    to the bridge once the model is up, a minute or two after the video (the bridge's own model answers until then).
    Weights and compile caches stay on a Volume, so only the first container downloads the model."""

    def __init__(self, model: str):
        import secrets
        import threading
        self.model, self.key, self.endpoint = model, secrets.token_urlsafe(32), None
        self.ready = threading.Event()
        threading.Thread(target=self._start, daemon=True).start()

    def _start(self):
        import os
        import subprocess
        import threading
        import urllib.request
        env = {**os.environ, "HF_HOME": "/llm/hf", "VLLM_CACHE_ROOT": "/llm/vllm",
               "TORCHINDUCTOR_CACHE_DIR": "/llm/inductor", "TRITON_CACHE_DIR": "/llm/triton",
               "VLLM_USE_DEEP_GEMM": "0"}     # DeepGEMM compiles its kernels with nvcc 12.9+; vLLM has others for FP8
        proc = subprocess.Popen(
            ["/opt/llm/bin/vllm", "serve", self.model, "--host", "0.0.0.0", "--port", str(LLM_PORT), "--api-key", self.key,
             "--language-model-only",                       # text only: the vision encoder stays unloaded
             "--gdn-prefill-backend", "triton",             # rather than FlashInfer's, compiled at start
             "--max-model-len", "16384", "--max-num-seqs", "4", "--max-num-batched-tokens", "4096",
             # a fixed cache rather than a share of the GPU: FlashHead and the voice need theirs (~19 GB); the share
             # only has to fit in what is free when vLLM starts
             "--kv-cache-memory-bytes", str(4 << 30), "--gpu-memory-utilization", "0.6",
             "--default-chat-template-kwargs", json.dumps({"enable_thinking": False}),
             # Qwen's settings for chat without thinking (the bridge sends the temperature)
             "--override-generation-config", json.dumps({"top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}),
             "--disable-uvicorn-access-log"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda: [print("[llm]", line.rstrip()) for line in proc.stdout], daemon=True).start()
        while proc.poll() is None:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{LLM_PORT}/health", timeout=2)
                break
            except OSError:
                time.sleep(2)
        llm_cache.commit()                                  # the download, even if vLLM failed after it
        if proc.poll() is not None:
            print(f"[llm] vLLM exited ({proc.returncode})")
            return
        self._tunnel = modal.forward(LLM_PORT)             # open for the container's life
        self.endpoint = {"url": self._tunnel.__enter__().url + "/v1", "key": self.key, "model": self.model}
        self.ready.set()


# scaledown_window: keep a container warm for 5 min after the last call, so pauses in a chat don't pay a cold start.
# timeout: one live() call lasts as long as the page's conversation (it ends itself when the page goes quiet).
# max_containers: one GPU per preset at most; a second call waits for the first rather than renting another.
@app.cls(image=image, gpu="H100", volumes={"/cache": cache, "/llm": llm_cache}, timeout=4 * 3600, scaledown_window=300,
         max_containers=1)
class ProStream:
    attn: str = modal.parameter(default="fa2")
    compile: bool = modal.parameter(default=True)   # torch.compile model + VAE (FlashHead's default)
    vae: str = modal.parameter(default="wan")       # wan = full Wan 2.1 decoder, tae = tiny TAEHV decoder
    fp8: bool = modal.parameter(default=False)      # FP8 dynamic quantization of the 1.3B model (torchao)
    steps: int = modal.parameter(default=4)         # denoising steps (Pro is distilled for 4)
    warmup: bool = modal.parameter(default=True)    # compile on 2 s of silence at startup
    tag: str = modal.parameter(default="")      # distinct value = fresh container (cold-start test)
    llm: str = modal.parameter(default="")      # the character's chat model (Hugging Face repo), served beside the video

    @modal.enter()
    def load(self):
        import os
        import sys
        t0 = time.time()
        self.chat = Chat(self.llm) if self.llm else None    # first, while the GPU is still empty
        self.voice = Voice()                        # loads alongside FlashHead
        os.chdir("/root/fh")
        sys.path.insert(0, "/root/fh")
        import flash_head.src.modules.flash_head_model as fhm
        fhm.SAGE_ATTN_AVAILABLE = fhm.SAGE_ATTN_AVAILABLE and self.attn == "sage"
        fhm.FLASH_ATTN_3_AVAILABLE = False
        fhm.FLASH_ATTN_2_AVAILABLE = fhm.FLASH_ATTN_2_AVAILABLE and self.attn == "fa2"
        import flash_head.src.pipeline.flash_head_pipeline as fhp
        import torch
        fhp.COMPILE_MODEL = self.compile and not self.fp8      # FP8 must quantize before compiling
        fhp.COMPILE_VAE = self.compile
        import flash_head.inference as fhi
        from flash_head.inference import get_audio_embedding, get_base_data, get_infer_params, get_pipeline, run_pipeline
        self._emb, self._run, self._base = get_audio_embedding, run_pipeline, get_base_data
        self.pipe = get_pipeline(world_size=1, ckpt_dir="models/SoulX-FlashHead-1_3B",
                                 wav2vec_dir="models/wav2vec2-base-960h", model_type="pro")
        fhi.infer_params["sample_steps"] = self.steps
        if self.fp8:
            from torchao.quantization import float8_dynamic_activation_float8_weight, quantize_
            quantize_(self.pipe.model, float8_dynamic_activation_float8_weight())
            if self.compile:
                self.pipe.model = torch.compile(self.pipe.model)
        if self.vae == "tae":
            sys.path.insert(0, "/root/taehv")
            from taehv import TAEHV
            tae = TAEHV("/root/taehv/taew2_1.pth").to("cuda", torch.float16).eval()

            @torch.no_grad()
            def tae_decode(zs):          # Wan wrapper contract: (C,T,H,W) latents -> [1,3,T',H',W'] in [-1,1]
                v = tae.decode_video(zs.unsqueeze(0).permute(0, 2, 1, 3, 4).to(torch.float16),
                                     parallel=True, show_progress_bar=False)
                return (v.permute(0, 2, 1, 3, 4) * 2 - 1).to(zs.dtype)
            tae_decode = torch.compile(tae_decode) if self.compile else tae_decode
            wan_decode = self.pipe.vae.decode
            self.pipe.vae.decode = lambda zs: tae_decode(zs) if self._tiny else wan_decode(zs)
        self._tiny = False      # the warm-up below compiles Wan's decoder as the best preset does, then the tiny one
        self.p = get_infer_params()
        t_load = time.time() - t0
        t1 = time.time()
        self.face_sha = ""
        if self.warmup:
            # compile + autotune on silence in both modes (the app uses whole-line), on the default face, which
            # is recorded so a client sending that same photo doesn't pay a face switch on its first line
            self._set_face(_default_face())
            for mode in ("once", "stream"):
                list(self._chunks(__import__("numpy").zeros(16000 * 2, "float32"), mode))
            # and a few live chunks: a chunk after the first one otherwise compiled on the first real line (15-57 s)
            self.pipe.reset_person_name()
            timeline = Timeline()
            for tiny in (False, True, False):
                self._live_chunk(timeline, tiny)
            self.pipe.reset_person_name()
            self.pipe.generator.manual_seed(42)
        t_warm = time.time() - t1
        cache.commit()
        self.startup = {"gpu": __import__("torch").cuda.get_device_name(0), "attn": self.attn, "compile": self.compile,
                        "vae": self.vae, "fp8": self.fp8, "steps": self.steps, "llm": self.llm,
                        "attn_active": {"sage": fhm.SAGE_ATTN_AVAILABLE, "fa2": fhm.FLASH_ATTN_2_AVAILABLE},
                        "load_s": round(t_load, 1), "warmup_compile_s": round(t_warm, 1)}

    def _chunks(self, audio, mode="stream"):
        """Yields (frames uint8, timings) per chunk, mirroring the official generate_video.py (Soul-AILab, May 2026).
        Since that version, run_pipeline returns the whole 33-frame window, whose first 5 frames repeat the end of
        the previous chunk; they must be dropped here or every chunk replays 0.2 s and the video drifts off the audio.
        stream: each chunk's audio features see only past audio; 28 new frames per chunk.
        once:   the whole line is encoded first, so features also see the audio after them; chunk 0 keeps all
                33 frames (they line up with audio frames 0-32), later chunks add 28."""
        import contextlib
        import io
        import re
        from collections import deque
        import numpy as np
        import torch
        p = self.p
        sr, fps, frame_num, motion = p["sample_rate"], p["tgt_fps"], p["frame_num"], p["motion_frames_num"]
        slice_len = frame_num - motion
        step, window_samples = slice_len * sr // fps, frame_num * sr // fps
        if mode == "once":
            short = max(0, window_samples - len(audio))                        # lines under 1.32 s
            audio = np.pad(audio, (0, short + (-(len(audio) + short - window_samples)) % step))
            t0 = time.time()
            emb_all = self._emb(self.pipe, audio)
            t_enc = time.time() - t0
            # +1 keeps the final window (the official range() drops the last 1.12 s of the line)
            windows = [emb_all[:, i * slice_len:i * slice_len + frame_num].contiguous()
                       for i in range((emb_all.shape[1] - frame_num) // slice_len + 1)]
        else:
            audio = np.pad(audio, (0, (-len(audio)) % step))
            end_idx = p["cached_audio_duration"] * fps
            dq = deque([0.0] * (sr * p["cached_audio_duration"]), maxlen=sr * p["cached_audio_duration"])
            windows, t_enc = [None] * (len(audio) // step), 0.0
        for k, window in enumerate(windows):
            torch.cuda.synchronize()
            t0 = time.time()
            if window is not None:
                emb = window
            else:
                dq.extend(audio[k * step:(k + 1) * step].tolist())
                emb = self._emb(self.pipe, np.array(dq), end_idx - frame_num, end_idx)
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                frames = self._run(self.pipe, emb)
            if mode != "once" or k > 0:
                frames = frames[motion:]                                       # carry-over frames, already shown
            frames = frames.to(torch.uint8).cpu().numpy()
            gen = time.time() - t0
            txt = log.getvalue()
            yield frames, {"gen_s": round(gen, 3), "line_encode_s": round(t_enc, 3) if k == 0 else 0.0,
                           "denoise_s": round(sum(map(float, re.findall(r"denoise per step: ([\d.]+)s", txt))), 3),
                           "decode_s": round(sum(map(float, re.findall(r"decode video frames: ([\d.]+)s", txt))), 3),
                           "encode_s": round(sum(map(float, re.findall(r"encode motion frames: ([\d.]+)s", txt))), 3)}

    def _live_chunk(self, timeline: Timeline, tiny: bool = False):
        """Generates the timeline's next chunk; returns (its new frames as uint8 RGB, seconds taken).
        tiny: decode it with the tiny VAE, if this preset has it. The pipeline continues each window from its last
        5 frames, decoded and encoded again, so the tiny decoder's loss carries over and adds up: in silence, with
        little motion to redraw the face, it smeared and broke into blotches after 20-30 s. Wan's own decoder kept
        it (2 minutes of silence: at most a passing tint), but it can't share the GPU with Chatterbox (6 s of
        stalls in 36 s), so the tiny one only serves while the character is being voiced here."""
        import contextlib
        import io
        import torch
        torch.cuda.synchronize()
        t0 = time.time()
        self._tiny = tiny and self.vae == "tae"
        pcm, offset = timeline.window()
        emb = self._emb(self.pipe, pcm)[:, offset:offset + WINDOW].contiguous()
        with contextlib.redirect_stdout(io.StringIO()):
            frames = self._run(self.pipe, emb)
        if timeline.chunk:
            frames = frames[CARRY:]                       # carry-over frames, already shown
        frames = frames.to(torch.uint8).cpu().numpy()
        timeline.advance()
        return frames, time.time() - t0

    @modal.method(is_generator=True)
    def live(self, inbox: modal.Queue, face: bytes = b"", reset: bool = True, quality: int = 90):
        """One continuous video for the app: silence (the face keeps moving) except for the lines the bridge writes into
        the timeline, chunks generated a little ahead of the page's playhead. Frames are numbered from the start of
        the call, so a line's voice starts on the frame its "line" event names, and the two can't drift apart.
        A line comes either as audio the bridge voiced, or as text this container voices with Chatterbox (the character's
        emotional voice, in the timbre of a reference clip the bridge sends first). With "stream", a clip is voiced
        in pieces of about a second, each a "line" event of its own, laid end to end on the timeline as they come,
        and the video waits for the next piece rather than make silent frames where it goes.
        inbox:  {"at": frame the page shows}  {"say": 16 kHz int16 bytes, "id", "part", "last"}
                {"reference": wav bytes, "voice": name}  {"speak": text, "voice", "language", "exaggeration", "cfg",
                "id", "part", "last", "stream"}  {"narrate": wav bytes, "id", "part", "last"}  {"cut": True}
                {"stop": True}
        yields: {"type": "live"} first, then "frames" {start, frames: [JPEG]}, "line" {id, part, last, frame, frames,
                and audio (wav bytes) when voiced here}, "cut" {frame: the first silent frame}, "error" {id, error},
                "llm" {url, key, model} once the chat model is up (if this container has one), and "end" {reason}
                when it stops by itself."""
        import hashlib
        import io
        import queue
        import threading
        import wave
        from concurrent.futures import ThreadPoolExecutor
        import cv2
        from scipy.signal import resample_poly
        if face and hashlib.sha1(face).hexdigest() != self.face_sha:
            self._set_face(face)
        elif reset:
            self.pipe.reset_person_name()
            self.pipe.generator.manual_seed(42)
        events: queue.Queue = queue.Queue(maxsize=3)
        done = threading.Event()
        to_voice: queue.Queue = queue.Queue()       # text lines and reference clips, in the order they came
        voiced: queue.Queue = queue.Queue()         # lines ready for the timeline
        cuts = [0]                                  # a cut drops the lines voiced (or being voiced) before it

        def clip(pcm: bytes, rate: int) -> dict:
            """A voiced clip as the page plays it (WAV) and as the model hears it (16 kHz float)."""
            pcm = np.frombuffer(pcm, "<i2")
            out = io.BytesIO()
            with wave.open(out, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(pcm.tobytes())
            heard = resample_poly(pcm.astype(np.float32) / 32768, 16000, rate).astype(np.float32)
            return {"pcm": heard, "audio": out.getvalue(), "mime": "audio/wav"}

        pieces = {}                                 # a streamed line's pieces so far: they number its parts

        def stream_line(m, reference):
            """A clip voiced in pieces of about a second, each into the timeline as it comes; "more" tells the
            video loop that more of the line is coming, so it waits for it rather than make its frames silent."""
            n = pieces.get(m.get("id"), 0)
            try:
                if reference:
                    self.voice.prepare(reference)
                for pcm, rate, final in self.voice.stream(m["speak"], m.get("language", "en"),
                                                          m.get("exaggeration", 0.5), m.get("cfg", 0.5)):
                    if m["cut"] != cuts[0]:
                        continue                    # read to its end all the same: the worker is still sending
                    last = bool(m.get("last") and final)
                    voiced.put({**clip(pcm, rate), "cut": m["cut"], "id": m.get("id"), "part": n, "last": last,
                                "more": not last})
                    n += 1
            except Exception as e:
                events.put({"type": "error", "id": m.get("id"), "error": f"voice: {e}"})
            pieces[m.get("id")] = n
            if m.get("last"):
                voiced.put({"cut": m["cut"], "more": False})
                if not n and m["cut"] == cuts[0]:
                    events.put({"type": "error", "id": m.get("id"), "error": "voice: no speech came out"})

        def narrate(m):
            """The narrator's line, voiced by the bridge (WAV): in turn with the character's, heard on the page, and
            silence for the model, so the mouth stays still. Numbered with the streamed line's pieces."""
            n = pieces.get(m.get("id"), 0)
            with wave.open(io.BytesIO(m["narrate"])) as w:
                said = clip(w.readframes(w.getnframes()), w.getframerate())
            voiced.put({**said, "pcm": np.zeros_like(said["pcm"]), "cut": m["cut"], "id": m.get("id"), "part": n,
                        "last": bool(m.get("last")), "more": False})
            pieces[m.get("id")] = n + 1

        def voice_line(m, references):
            if "narrate" in m:
                if m["cut"] == cuts[0]:
                    narrate(m)
                return
            if "reference" in m:
                references[m["voice"]] = m["reference"]
                try:
                    self.voice.prepare(m["reference"])     # now, rather than on the first line
                except Exception as e:
                    print(f"[voice] reference: {e!r}")
                return
            if m["cut"] != cuts[0]:
                return
            if m.get("stream"):
                stream_line(m, references.get(m.get("voice"), b""))
                return
            try:
                pcm, rate = self.voice.speak(m["speak"], references.get(m.get("voice"), b""), m.get("language", "en"),
                                             m.get("exaggeration", 0.5), m.get("cfg", 0.5))
            except Exception as e:
                events.put({"type": "error", "id": m.get("id"), "error": f"voice: {e}"})
                return
            if m["cut"] != cuts[0]:
                return
            voiced.put({**clip(pcm, rate), "cut": m["cut"], **{k: m.get(k) for k in ("id", "part", "last")}})

        def voice_lines():
            """In order; to_voice's unfinished count says whether Chatterbox is still at work."""
            references = {}
            while (m := to_voice.get()) is not None:
                voice_line(m, references)
                to_voice.task_done()

        def place(m, pcm):
            start, n = timeline.say(pcm)
            events.put({"type": "line", "frame": start, "frames": n, "part": m.get("part", 0),
                        **{k: m[k] for k in ("id", "last", "audio", "mime") if k in m}})

        timeline = Timeline()

        def generate():
            """The GPU's loop, in its own thread: while the caller encodes and sends a chunk, the next one is made
            (one after the other took longer than real time)."""
            playhead, heard, said, gen_s = 0, time.time(), time.time(), 0.85
            streaming = False                       # a line's audio is still coming in pieces

            def held() -> bool:
                """A streaming line's audio should cover the next chunk's window (and a little past it, which
                the model's features look at) before the chunk is made: else the window's end comes out silent,
                and the next piece goes after it, a gap. It waits while the chunk can still be made in time."""
                return (streaming and timeline.speech_end < STEP * timeline.chunk + WINDOW + AHEAD
                        and timeline.next_new - playhead > 4 + int(25 * (gen_s + 0.25)))

            try:
                while not done.is_set():
                    # Keep the next chunk's first frame far enough ahead of the playhead to arrive before it is due:
                    # its generation, the trip to the page, and the playhead report's own delay.
                    lead = 4 + int(25 * (gen_s + 0.7))
                    waiting = timeline.next_new - playhead > lead or held()
                    try:
                        msgs = inbox.get_many(64, block=waiting, timeout=0.05 if waiting else None) or []
                    except queue.Empty:
                        msgs = []
                    for m in msgs:
                        if "at" in m:
                            playhead, heard = m["at"], time.time()
                        elif "say" in m:
                            place(m, np.frombuffer(m["say"], np.int16).astype(np.float32) / 32768)
                            said = time.time()
                        elif "speak" in m or "reference" in m or "narrate" in m:
                            to_voice.put({**m, "cut": cuts[0]})
                            said = time.time()
                        elif "cut" in m:
                            cuts[0] += 1
                            streaming = False
                            events.put({"type": "cut", "frame": timeline.cut()})
                        elif "stop" in m:
                            return
                    while not voiced.empty():                       # lines voiced here since the last look
                        m = voiced.get()
                        if m["cut"] == cuts[0]:
                            if "pcm" in m:
                                place(m, m.pop("pcm"))
                            streaming = m.get("more", False)
                    if time.time() - heard > HEARTBEAT_S or time.time() - said > QUIET_S:
                        events.put({"type": "end", "reason": "page gone" if time.time() - heard > HEARTBEAT_S else "quiet"})
                        return
                    if timeline.next_new - playhead > lead or held():
                        continue
                    start = timeline.next_new
                    frames, t = self._live_chunk(timeline, streaming or to_voice.unfinished_tasks > 0)
                    gen_s = 0.8 * gen_s + 0.2 * t
                    events.put({"type": "frames", "start": start, "rgb": frames, "gen_s": round(t, 3)})
            except Exception as e:
                events.put({"type": "error", "error": repr(e)})
            finally:
                events.put(None)

        params = [cv2.IMWRITE_JPEG_QUALITY, quality]

        def jpeg(rgb):
            return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), params)[1].tobytes()

        def chat_ready():
            while self.chat and not done.is_set():
                if self.chat.ready.wait(1):
                    events.put({"type": "llm", **self.chat.endpoint})
                    return

        worker = threading.Thread(target=generate, daemon=True)
        worker.start()
        threading.Thread(target=voice_lines, daemon=True).start()
        threading.Thread(target=chat_ready, daemon=True).start()
        yield {"type": "live", **self.startup}
        try:
            with ThreadPoolExecutor(4) as pool:
                while (event := events.get()) is not None:
                    if "rgb" in event:
                        t0 = time.time()
                        event["frames"] = list(pool.map(jpeg, event.pop("rgb")))
                        event["jpeg_s"] = round(time.time() - t0, 3)
                    yield event
        finally:                      # the caller stopped listening: stop generating
            done.set()
            to_voice.put(None)
            while worker.is_alive():
                try:
                    events.get(timeout=0.1)
                except queue.Empty:
                    pass

    @modal.method()
    def voice_bench(self, reference: bytes, lines: list[tuple[str, str]]) -> list[dict]:
        """How fast the voice is with nothing else on the GPU: seconds to voice each (text, language) line."""
        out = []
        for text, language in lines:
            t = time.time()
            pcm, rate = self.voice.speak(text, reference, language, 0.8, 0.3)
            out.append({"text": text, "audio_s": round(len(pcm) / 2 / rate, 2), "took_s": round(time.time() - t, 2)})
        return out

    @modal.method()
    def voice_stream_test(self, reference: bytes, text: str, language="en", exaggeration=0.5, cfg=0.5,
                          options: dict | None = None) -> dict:
        """One line streamed as in a call, for listening to its joins: {pcm (16-bit), rate, joins (the sample each
        piece starts at), took_s}; with options None, the line voiced whole instead (joins [])."""
        t = time.time()
        self.voice.prepare(reference)
        if options is None:
            pcm, rate = self.voice.speak(text, b"", language, exaggeration, cfg)
            return {"pcm": pcm, "rate": rate, "joins": [], "took_s": round(time.time() - t, 2)}
        pieces, rate = [], 24000
        for pcm, rate, _ in self.voice.stream(text, language, exaggeration, cfg, **options):
            pieces.append(pcm)
        joins = list(np.cumsum([len(p) // 2 for p in pieces])[:-1])
        return {"pcm": b"".join(pieces), "rate": rate, "joins": [int(j) for j in joins], "took_s": round(time.time() - t, 2)}

    @modal.method()
    def release(self) -> None:
        """Shuts this container down now rather than after scaledown_window (the page has closed)."""
        import modal.experimental
        modal.experimental.stop_fetching_inputs()

    @modal.method()
    def stats(self) -> dict:
        import subprocess
        used, total = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True).stdout.split(",")
        return {**self.startup, "gpu_memory_gb": [round(int(used) / 1024, 1), round(int(total) / 1024, 1)],
                "llm_ready": bool(self.chat and self.chat.ready.is_set())}

    def _set_face(self, photo: bytes) -> float:
        import hashlib
        t0 = time.time()
        Path("/tmp/face.png").write_bytes(photo)
        self._base(self.pipe, cond_image_path_or_dir="/tmp/face.png", base_seed=42, use_face_crop=False)
        self.face_sha = hashlib.sha1(photo).hexdigest()
        return round(time.time() - t0, 2)

    @modal.method()
    def set_face(self, photo: bytes) -> float:
        return self._set_face(photo)

    @modal.method(is_generator=True)
    def stream(self, pcm16k: bytes, mode: str = "stream", reset: bool = False, fmt: str = "jpg", face: bytes = b""):
        """reset=True restarts from the photo (like a fresh clip); False continues from the last line.
        face: optional photo bytes; switched to (which also restarts motion) only when it differs from the
        current one, so any container serving the call ends up on the right face.
        fmt: jpg for transport, png for lossless diagnostics."""
        import hashlib
        import cv2
        import numpy as np
        if face and hashlib.sha1(face).hexdigest() != self.face_sha:
            self._set_face(face)
        elif reset:
            self.pipe.reset_person_name()
            self.pipe.generator.manual_seed(42)
        audio = np.frombuffer(pcm16k, dtype=np.float32)
        for i, (frames, t) in enumerate(self._chunks(audio, mode)):
            t0 = time.time()
            params = [cv2.IMWRITE_JPEG_QUALITY, 94] if fmt == "jpg" else []
            jpgs = [cv2.imencode(f".{fmt}", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), params)[1].tobytes() for f in frames]
            t["jpeg_s"] = round(time.time() - t0, 3)
            yield {"i": i, "frames": jpgs, **t}


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=1800)
def official(photo: bytes, wav: bytes, sage: bool) -> bytes:
    """FlashHead's own generate_video.py (Pro, stream mode) in this image; sage=False forces FlashAttention-2
    (the script picks SageAttention automatically whenever it is installed)."""
    import os
    import subprocess
    Path("/tmp/face.png").write_bytes(photo)
    Path("/tmp/line.wav").write_bytes(wav)
    code = ("import sys, runpy; sys.path.insert(0, '/root/fh');"
            "import flash_head.src.modules.flash_head_model as m;"
            f"m.SAGE_ATTN_AVAILABLE = m.SAGE_ATTN_AVAILABLE and {sage};"
            "sys.argv = ['generate_video.py', '--ckpt_dir', 'models/SoulX-FlashHead-1_3B', '--wav2vec_dir',"
            " 'models/wav2vec2-base-960h', '--model_type', 'pro', '--cond_image', '/tmp/face.png',"
            " '--audio_path', '/tmp/line.wav', '--save_file', '/tmp/out.mp4'];"
            "runpy.run_path('generate_video.py', run_name='__main__')")
    r = subprocess.run(["python", "-c", code], cwd="/root/fh", capture_output=True, text=True, env=dict(os.environ))
    print(f"official sage={sage} rc={r.returncode}\n{(r.stdout + r.stderr)[-1500:]}")
    return Path("/tmp/out.mp4").read_bytes()


@app.local_entrypoint()
def diag():
    """Which part of my service adds jitter? Same photo + line; FlashAttention-2 unless noted; lossless frames."""
    import subprocess
    import librosa
    import numpy as np
    test = PROJECT / "staging" / "talkinghead-test"
    out = test / "diag"
    out.mkdir(exist_ok=True)
    photo, wav = (test / "face_512.png").read_bytes(), (test / "line_16k.wav").read_bytes()
    pcm = librosa.load(str(test / "line_16k.wav"), sr=16000)[0].astype(np.float32)
    calls = {"O_official_fa2": official.spawn(photo, wav, False)}
    # N must now match the official script frame for frame; F is the whole-line mode built on the same fix
    for name, warm, mode in (("N_service_nowarmup", False, "stream"), ("F_service_wholeline", True, "once")):
        svc = ProStream(attn="fa2", warmup=warm, tag=f"diag-{name}-{int(time.time())}")
        svc.set_face.remote(photo)
        frames = []
        for c in svc.stream.remote_gen(pcm.tobytes(), mode=mode, reset=False, fmt="png"):
            frames += c["frames"]
        print(name, "frames", len(frames), "for", round(len(pcm) / 16000 * 25), "audio frames")
        tmp = out / f"{name}_frames"
        tmp.mkdir(exist_ok=True)
        for k, f in enumerate(frames):
            (tmp / f"{k:05d}.png").write_bytes(f)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "25", "-i", str(tmp / "%05d.png"),
                        "-i", str(test / "line_16k.wav"), "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-shortest", str(out / f"{name}.mp4")], check=True)
        print("wrote", name)
    for name, call in calls.items():
        (out / f"{name}.mp4").write_bytes(call.get())
        print("wrote", name)


@app.local_entrypoint()
def main(gpu: str = "H100", attn: str = "fa2", compile: bool = True, mode: str = "stream",
         vae: str = "wan", fp8: bool = False, steps: int = 4, tag: str = "", preset: str = ""):
    import librosa
    import numpy as np
    if preset:
        gpu = PRESETS[preset]["gpu"]
        attn, vae, steps = (PRESETS[preset]["params"][k] for k in ("attn", "vae", "steps"))
    test = PROJECT / "staging" / "talkinghead-test"
    pcm = librosa.load(str(test / "line_16k.wav"), sr=16000)[0].astype(np.float32)
    svc = ProStream.with_options(gpu=gpu)(attn=attn, compile=compile, vae=vae, fp8=fp8, steps=steps,
                                          tag=tag or f"{gpu}-{attn}-{int(time.time())}")

    t0 = time.time()
    startup = svc.stats.remote()                       # cold start: container + weights + warm compile
    cold_s = time.time() - t0
    face_s = svc.set_face.remote((test / "face_512.png").read_bytes())

    runs = []
    for attempt in range(2):                           # second pass = steady state
        t_call = time.time()
        chunks, frames = [], []
        for c in svc.stream.remote_gen(pcm.tobytes(), mode=mode, reset=True):
            arrive = time.time() - t_call
            got = c.pop("frames")
            chunks.append({**c, "arrive_s": round(arrive, 3), "start_frame": len(frames), "n_frames": len(got)})
            frames += got
        audio_s = len(pcm) / 16000
        # playback starts at first arrival; every later chunk must arrive before its first frame is due (25 fps)
        slack = [round(chunks[0]["arrive_s"] + c["start_frame"] / 25 - c["arrive_s"], 3) for c in chunks]
        runs.append({"first_frames_s": chunks[0]["arrive_s"], "total_s": chunks[-1]["arrive_s"],
                     "audio_s": round(audio_s, 2), "min_slack_s": min(slack), "chunks": chunks})
    report = {"cold_start_s": round(cold_s, 1), "set_face_s": face_s, "startup": startup, "runs": runs}

    stem = (f"stream_{gpu}_{attn}{'' if compile else '_eager'}{'_once' if mode == 'once' else ''}"
            f"{'_tae' if vae == 'tae' else ''}{'_fp8' if fp8 else ''}{f'_{steps}step' if steps != 4 else ''}"
            f"{'_' + tag if tag else ''}").replace("-", "_")
    (test / f"{stem}.json").write_text(json.dumps(report, indent=1))
    tmp = test / f"{stem}_frames"
    tmp.mkdir(exist_ok=True)
    for k, f in enumerate(frames):
        (tmp / f"{k:05d}.jpg").write_bytes(f)
    import subprocess
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "25", "-i", str(tmp / "%05d.jpg"),
                    "-i", str(test / "line_16k.wav"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(test / f"{stem}.mp4")], check=True)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=1))
    for r in runs:
        print({k: v for k, v in r.items() if k != "chunks"},
              "per-chunk gen:", [c["gen_s"] for c in r["chunks"]],
              "denoise/decode/encode (chunk 1):", [r["chunks"][1][k] for k in ("denoise_s", "decode_s", "encode_s")]
              if len(r["chunks"]) > 1 else None)
