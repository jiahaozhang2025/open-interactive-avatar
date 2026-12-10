"""Qwen3-TTS (Alibaba's Qwen, Apache 2.0) on a Modal GPU: the characters' voices, in English and Chinese.

Each persona's voice was designed once from a description of the character (the VoiceDesign model, design()), on a
line in their own language; everything they say is that clip cloned (the Base model, 1.7B), so they keep one voice in
both languages. Lines are voiced by vLLM-Omni's server in the container (Voice), several times faster than the plain
qwen-tts package; the bridge sends each line with the voice to take, and its reference clip the first time a
container hears of that voice (it answers {need_reference} until then). It sends the clip without its transcript,
which vLLM-Omni takes as cloning the voice from its voice print alone (x-vector): with the transcript, a line said
quite unlike the clip (laughing, excited) often came out in someone else's voice (see the README).

    python -m modal deploy tools/talkinghead_modal/qwen3_tts_voice.py
    python -m modal run tools/talkinghead_modal/qwen3_tts_voice.py::design --description "..." --text "..." --language zh --out ref.wav
    python -m modal run tools/talkinghead_modal/qwen3_tts_voice.py::bench --refs DIR --out DIR [--gpu L4]

design() writes a new voice's reference clip; bench() voices the comparison lines (LINES) in each voice in REFS
(<name>.wav, with its words in <name>.txt) and writes OUT/<name>-<lang>_<line>.wav and OUT/timings.json.

Before a snapshot is taken the container warms up on a voice: voices/warm.wav in your private folder
(OPEN_AVATAR_PRIVATE, or private/ in the repo), any 5-10 s clip of one voice, with its words in warm.txt.
Without it the deploy still works, and a new container's first lines compile their kernels (7-14 s for the first).
"""
import io
import json
import os
import time
from pathlib import Path

import modal

BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DESIGN = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
GPU = "A10G"
PORT = 8091
LANGUAGE = {"en": "English", "zh": "Chinese"}

app = modal.App("qwen3-tts-voice")
cache = modal.Volume.from_name("qwen3-tts-cache", create_if_missing=True)
# vLLM-Omni's own image (vLLM 0.32, CUDA 13; Modal's driver has CUDA 13.3), with the Base model baked in
serve_image = (
    modal.Image.from_registry("vllm/vllm-omni:v0.32.0-x86_64",
                              setup_dockerfile_commands=["RUN ln -sf $(which python3) /usr/bin/python || true"])
    .entrypoint([])
    .env({"HF_HOME": "/models/hf", "VLLM_CACHE_ROOT": "/cache/vllm", "TORCHINDUCTOR_CACHE_DIR": "/cache/inductor",
          "TRITON_CACHE_DIR": "/cache/triton"})
    .run_commands(f"python -c \"from huggingface_hub import snapshot_download as s; s('{BASE}')\"")
)
# the plain package, for designing a voice (rarely: once per persona)
design_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("sox", "libsox-dev", "ffmpeg")
    .pip_install("torch==2.8.0", "torchaudio==2.8.0", "qwen-tts==0.1.1", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/models/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .run_commands(f"python -c \"from huggingface_hub import snapshot_download as s; s('{DESIGN}')\"")
)


def _seconds(wav: bytes) -> float:
    import soundfile as sf
    info = sf.info(io.BytesIO(wav))
    return round(info.frames / info.samplerate, 2)


# a voice to warm up on before the snapshot (see the top), baked into the image when you have one
_HERE = Path(__file__).resolve()   # (in the container this file sits at /root, with no repo around it)
WARM_LOCAL = Path(os.environ.get("OPEN_AVATAR_PRIVATE")
                  or (_HERE.parents[2] / "private" if len(_HERE.parents) > 2 else "/nonexistent")) / "voices"
WARM_REF, WARM_TEXT = "/warm/warm.wav", "/warm/warm.txt"
WARM_LINES = [("en", "Hi."), ("en", "Hey, you're back! I was just thinking about our last chat."),
              ("en", "Mm, is that so? And who exactly talked you into that haircut? Tell me everything, slowly."),
              ("zh", "你好呀。"), ("zh", "你回来啦！我刚刚还在想我们上次聊的事呢。"), ("zh", "哦？是吗？那是谁劝你剪了这个发型的呀？快告诉我。")]
if (WARM_LOCAL / "warm.wav").is_file() and (WARM_LOCAL / "warm.txt").is_file():
    serve_image = (serve_image.add_local_file(WARM_LOCAL / "warm.wav", WARM_REF)
                   .add_local_file(WARM_LOCAL / "warm.txt", WARM_TEXT))


# A GPU memory snapshot (Modal, alpha) is taken once vLLM-Omni is up and warm, so a new container restores it in
# seconds rather than starting vLLM-Omni again (about 5 minutes on an A10G, most of it compiling).
@app.cls(gpu=GPU, image=serve_image, volumes={"/cache": cache}, timeout=600, scaledown_window=300, max_containers=1,
         enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True})
class Voice:
    @modal.enter(snap=True)
    def start(self):
        import subprocess

        import httpx
        import vllm_omni

        t = time.time()
        config = Path(vllm_omni.__file__).parent / "deploy" / "qwen3_tts.yaml"
        # its first start compiles the model (torch.compile, ~1.5 min a stage on an A10G), longer than vLLM-Omni's
        # 300 s for a stage to start; the compiled graphs are kept on the volume for the next container
        self.server = subprocess.Popen(["vllm", "serve", BASE, "--omni", "--deploy-config", str(config),
                                        "--host", "127.0.0.1", "--port", str(PORT), "--trust-remote-code",
                                        "--stage-init-timeout", "900", "--init-timeout", "1200"])
        self.http = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=120)
        saved = time.time()
        while True:
            if self.server.poll() is not None:
                cache.commit()              # what it compiled before it stopped
                raise RuntimeError(f"vLLM-Omni stopped with {self.server.returncode}")
            try:
                if self.http.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.time() - saved > 30:
                cache.commit()
                saved = time.time()
            time.sleep(1)
        cache.commit()
        print(f"[qwen3-tts] vLLM-Omni up in {time.time() - t:.1f} s")
        # the first lines of each length compile kernels (7-14 s for the first): done here, before the snapshot
        t = time.time()
        self.voices = set()
        if not Path(WARM_REF).is_file():
            print("[qwen3-tts] no warm-up voice baked in: the first lines will compile their kernels")
            return
        self._add("warm-up", Path(WARM_REF).read_bytes(), Path(WARM_TEXT).read_text(encoding="utf-8").strip())
        for language, line in WARM_LINES:
            self.http.post("/v1/audio/speech", json={"input": line, "voice": "warm-up", "language": LANGUAGE[language],
                                                     "response_format": "wav"}).raise_for_status()
        self.voices = set()
        print(f"[qwen3-tts] warmed up in {time.time() - t:.1f} s")

    @modal.enter(snap=False)
    def restore(self):
        import httpx
        self.http = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=120)   # not the snapshot's connections

    @modal.exit()
    def stop(self):
        self.server.terminate()

    def _add(self, voice: str, reference: bytes, reference_text: str) -> None:
        r = self.http.post("/v1/audio/voices", files={"audio_sample": ("ref.wav", reference, "audio/wav")},
                           data={"name": voice, "consent": "designed voice", "ref_text": reference_text})
        r.raise_for_status()
        self.voices.add(voice)

    @modal.method()
    def speak(self, text: str, language: str, voice: str, reference: bytes = b"", reference_text: str = "",
              instruction: str = "") -> dict:
        """The line in that voice, as 16-bit WAV: {wav, audio_s, took_s}, or {need_reference} if this container
        doesn't know the voice yet (then send its reference clip along, and the clip's transcript to clone it by
        continuing it; with none, it is cloned from its voice print alone)."""
        t = time.time()
        if voice not in self.voices:
            if not reference:
                return {"need_reference": True}
            self._add(voice, reference, reference_text)
        body = {"input": text, "voice": voice, "language": LANGUAGE.get(language, "Auto"), "response_format": "wav"}
        if instruction:
            body["instructions"] = instruction
        r = self.http.post("/v1/audio/speech", json=body)
        r.raise_for_status()
        return {"wav": r.content, "audio_s": _seconds(r.content), "took_s": round(time.time() - t, 2)}

    @modal.method()
    def stats(self) -> dict:
        return {"voices": sorted(self.voices)}


@app.cls(gpu=GPU, image=design_image, timeout=600, scaledown_window=60)
class Designer:
    @modal.enter()
    def load(self):
        import torch
        from qwen_tts import Qwen3TTSModel
        self.model = Qwen3TTSModel.from_pretrained(DESIGN, device_map="cuda:0", dtype=torch.bfloat16,
                                                   attn_implementation="sdpa")

    @modal.method()
    def design(self, text: str, language: str, description: str) -> bytes:
        """A new voice from a description, saying text: its reference clip, as WAV."""
        import soundfile as sf
        wavs, sr = self.model.generate_voice_design(text=text, language=LANGUAGE[language], instruct=description)
        buf = io.BytesIO()
        sf.write(buf, wavs[0], sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()


MOOD = {"happy": ("sounding happy and delighted", "语气开心雀跃"), "sad": ("gentle and sympathetic, a little sad", "语气温柔又心疼"),
        "playful": ("teasing and playful", "俏皮地逗人"), "excited": ("excited and thrilled", "惊喜又激动")}
LINES = {
    "en": [("greet", "happy", "Hey, you're back! I was just thinking about our last chat."),
           ("comfort", "sad", "Oh no... that sounds really hard. Do you want to talk about it?"),
           ("tease", "playful", "Mm, is that so? And who exactly talked you into that haircut?"),
           ("excited", "excited", "Wait, really? You actually did it? I'm so proud of you!")],
    "zh": [("greet", "happy", "你回来啦！我刚刚还在想我们上次聊的事呢。"),
           ("comfort", "sad", "唉，听起来真的好辛苦……要不要跟我说说？"),
           ("tease", "playful", "哦？是吗？那是谁劝你剪了这个发型的呀？"),
           ("excited", "excited", "真的假的？你居然做到了！我真为你骄傲！")],
}


@app.local_entrypoint()
def design(description: str, text: str, language: str = "zh", out: str = "ref.wav"):
    Path(out).write_bytes(Designer().design.remote(text, language, description))
    print(f"{out}; the voice in personas.json: {json.dumps({'qwen3': {'reference': out, 'text': text}}, ensure_ascii=False)}")


@app.local_entrypoint()
def bench(refs: str, out: str = "samples/voice_compare/qwen3-vllm", gpu: str = GPU):
    voice = Voice.with_options(gpu=gpu)()
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    times = []
    t0 = time.time()
    names = sorted(f.stem for f in Path(refs).glob("*.wav"))
    for pid in names:
        reference = (Path(refs) / f"{pid}.wav").read_bytes()
        ref_text = (Path(refs) / f"{pid}.txt").read_text(encoding="utf-8").strip()
        for lang, lines in LINES.items():
            for key, mood, text in lines:
                r = voice.speak.remote(text, lang, pid, reference, ref_text)
                (out_dir / f"{pid}-{lang}_{key}.wav").write_bytes(r["wav"])
                times.append({"clip": f"{pid}-{lang}_{key}", "audio_s": r["audio_s"], "took_s": r["took_s"]})
                print(f"{pid}-{lang}_{key}: {r['took_s']} s for {r['audio_s']} s")
    for key, mood, text in LINES["zh"]:      # does the clone take a mood? (the plain package's doesn't)
        r = voice.speak.remote(text, "zh", names[-1], instruction=MOOD[mood][1])
        (out_dir / f"{names[-1]}-mood-zh_{key}.wav").write_bytes(r["wav"])
        times.append({"clip": f"{names[-1]}-mood-zh_{key}", "audio_s": r["audio_s"], "took_s": r["took_s"]})
        print(f"{names[-1]}-mood-zh_{key}: {r['took_s']} s for {r['audio_s']} s")
    (out_dir / "timings.json").write_text(json.dumps({"gpu": gpu, "total_s": round(time.time() - t0, 1), "clips": times},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
