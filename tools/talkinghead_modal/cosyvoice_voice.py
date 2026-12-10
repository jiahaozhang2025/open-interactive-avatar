"""A character's Chinese voice on Modal: CosyVoice 3 (Fun-CosyVoice3-0.5B-2512, Alibaba's FunAudioLLM, Apache 2.0) on a small
GPU of its own, with no video, for the bridge (backend/cosyvoice.py). Its language model runs on vLLM.

The bridge sends each line with the voice to take: a reference clip and its transcript, kept by the container under
the name given (sent again when a new container doesn't know it), and how to say it, as an instruction in Chinese
("请用开心的语气说这句话。"), or none. It gets the line back as 16-bit WAV.

    python -m modal deploy tools/talkinghead_modal/cosyvoice_voice.py
    python -m modal run tools/talkinghead_modal/cosyvoice_voice.py --reference ref.wav --reference-text "..." --out DIR [--gpu L4]

`modal run` voices the test lines (LINES) on that GPU, into DIR/<line>.wav and DIR/timings.json.
"""
import json
import time
from pathlib import Path

import modal

COMMIT = "074ca6dc9e80"         # QwenAudio/CosyVoice (formerly FunAudioLLM/CosyVoice), 2026-05-25
MODEL = "/models/cv3"
PROMPT = "You are a helpful assistant.<|endofprompt|>"
GPU = "A10G"                    # an L4 took 1.2-1.7 s for a 4-6 s line, an A10G 0.8-1.1 s (see the README)

app = modal.App("cosyvoice-voice")
cache = modal.Volume.from_name("cosyvoice-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "sox", "libsox-dev", "ffmpeg", "build-essential")
    .run_commands(f"git clone --recursive https://github.com/QwenAudio/CosyVoice.git /opt/cosy && cd /opt/cosy"
                  f" && git checkout {COMMIT} && git submodule update --init --recursive")
    # what inference needs: not DeepSpeed, TensorRT (load_trt is off) or the web UI's packages. openai-whisper's
    # setup.py needs pkg_resources (gone from setuptools 81) and pyworld must build against the NumPy it runs with,
    # so both are built first, without build isolation.
    .run_commands("pip install 'setuptools<70' wheel cython numpy==1.26.4",
                  "pip install --no-build-isolation openai-whisper==20231117 pyworld==0.3.4",
                  "cd /opt/cosy && grep -vE '^(deepspeed|tensorrt|gradio|fastapi|uvicorn|grpcio-tools|tensorboard)'"
                  " requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt")
    # the RL weights (llm.rl.pt) misread fewer characters than the base ones
    .run_commands(f"python -c \"from huggingface_hub import snapshot_download as d; "
                  f"d('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', local_dir='{MODEL}')\"",
                  f"cp {MODEL}/llm.rl.pt {MODEL}/llm.pt")
    # its vLLM setup (CosyVoice's README): vLLM 0.11 with the transformers and NumPy it names (this brings torch 2.8)
    .run_commands("pip install vllm==0.11.0 transformers==4.57.1 numpy==1.26.4")
    # vLLM's compiled graphs, kept between containers (else each cold start compiles them again)
    .env({"VLLM_CACHE_ROOT": "/cache/vllm", "TORCHINDUCTOR_CACHE_DIR": "/cache/inductor",
          "TRITON_CACHE_DIR": "/cache/triton"})
)


# one container: a second would start from cold (~1.5 min) for lines the first voices in about a second each
@app.cls(gpu=GPU, image=image, volumes={"/cache": cache}, timeout=600, scaledown_window=300, max_containers=1)
class Voice:
    @modal.enter()
    def load(self):
        import shutil
        import sys
        sys.path[:0] = ["/opt/cosy", "/opt/cosy/third_party/Matcha-TTS"]
        from cosyvoice.cli.cosyvoice import AutoModel
        t = time.time()
        # CosyVoice writes its language model out for vLLM on first load; kept on the volume too
        exported, kept = Path(MODEL) / "vllm", Path("/cache/cv3-vllm")
        if kept.exists() and not exported.exists():
            shutil.copytree(kept, exported)
        self.model = AutoModel(model_dir=MODEL, fp16=True, load_vllm=True)
        if not kept.exists():
            shutil.copytree(exported, kept)
        cache.commit()
        self.load_s = time.time() - t
        self.voices = set()

    def _how(self, voice: str, instruction: str) -> str:
        """A kept voice, said as the instruction asks: CosyVoice's instruct mode is that voice's prompt with the
        instruction in place of the reference's transcript, and without its speech tokens for the language model."""
        if not instruction:
            return voice
        key = f"{voice}|{instruction}"
        spk = self.model.frontend.spk2info
        if key not in spk:
            how = {k: v for k, v in spk[voice].items() if not k.startswith("llm_prompt_speech_token")}
            how["prompt_text"], how["prompt_text_len"] = self.model.frontend._extract_text_token(
                f"You are a helpful assistant. {instruction}<|endofprompt|>")
            spk[key] = how
        return key

    @modal.method()
    def speak(self, text: str, voice: str, instruction: str = "", reference: bytes = b"",
              reference_text: str = "") -> dict:
        """{"wav", "audio_s", "took_s"}, or {"need_reference": True} when this container doesn't know the voice and
        no reference came with the line."""
        import io
        import numpy as np
        import soundfile as sf
        import torch
        t = time.time()
        if voice not in self.voices:
            if not reference:
                return {"need_reference": True}
            path = Path(f"/tmp/{voice}.wav")
            path.write_bytes(reference)
            self.model.add_zero_shot_spk(PROMPT + reference_text, str(path), voice)
            self.voices.add(voice)
        pieces = [p["tts_speech"] for p in self.model.inference_zero_shot(
            text, "", "", zero_shot_spk_id=self._how(voice, instruction), stream=False)]
        audio = torch.cat(pieces, dim=1).squeeze(0).float().cpu().numpy() if pieces else np.zeros(0, np.float32)
        wav = io.BytesIO()
        sf.write(wav, np.clip(audio, -1, 1), self.model.sample_rate, format="WAV", subtype="PCM_16")
        return {"wav": wav.getvalue(), "audio_s": len(audio) / self.model.sample_rate, "took_s": time.time() - t}

    @modal.method()
    def stats(self) -> dict:
        import torch
        return {"gpu": torch.cuda.get_device_name(), "load_s": self.load_s,
                "vram_gb": torch.cuda.max_memory_reserved() / 2**30}


LINES = [   # name, text, instruction (none: the voice as it is)
    ("greeting", "你好，欢迎来练习中文！今天想聊点什么？", ""),
    ("question", "你周末一般做什么？说慢一点也没关系，我听着呢。", ""),
    ("mixed", "我最近在读一本英文小说，叫《The Old Man and the Sea》，你读过吗？", ""),
    ("laugh", "你说你第一次做饭就把锅烧了？[laughter]那后来呢？", ""),
    ("happy", "太好了，你的面试通过了！我真替你高兴。", "请用开心的语气说这句话。"),
    ("sad", "其实今天我有点难过，一个老朋友要离开上海了。", "请用难过的语气说这句话。"),
]


@app.local_entrypoint()
def main(reference: str, reference_text: str, out: str, gpu: str = GPU):
    voice = Voice.with_options(gpu=gpu)()
    t = time.time()
    first = voice.speak.remote("你好呀，今天过得怎么样？", "test", "", Path(reference).read_bytes(), reference_text)
    result = {**voice.stats.remote(), "first_call_s": time.time() - t, "first_took_s": first["took_s"], "lines": {}}
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    for name, text, instruction in LINES:
        t = time.time()
        line = voice.speak.remote(text, "test", instruction)
        (folder / f"{name}.wav").write_bytes(line.pop("wav"))
        result["lines"][name] = {**line, "round_trip_s": time.time() - t, "text": text, "instruction": instruction}
        print(f"{name:9s} {line['audio_s']:4.1f} s of speech in {line['took_s']:.2f} s "
              f"({time.time() - t:.2f} s with the trip)")
    (folder / "timings.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print({k: v for k, v in result.items() if k != "lines"})
