"""VoxCPM2 (OpenBMB, Apache 2.0, 2B, 48 kHz) on a Modal GPU: a trial of it as the characters' voices in both languages.

Each persona's voice is designed from a description, on a line in the character's own language, and then cloned from
that clip for everything they say. Unlike Qwen3-TTS, a clone still takes a style in parentheses, so each line is said
in its mood ("(cheerful tone)...") in the character's one voice. An existing clip (--clip, with its words in a .txt next to it) is also
cloned closely, from the clip and its transcript, for a comparison with another model in the same voice.

    python -m modal run tools/talkinghead_modal/voxcpm2_voice.py --designs designs.json --out samples/voice_compare/voxcpm2 [--clip voice.wav] [--gpu L4]

designs.json: {"<name>": {"description": "Female, 26, ...", "text": "the line its clip says"}, ...}. The lines and
moods are qwen3_tts_voice.py's, so the two can be compared line by line.
"""
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import modal

MODEL = "openbmb/VoxCPM2"
GPU = "A10G"

app = modal.App("voxcpm2-voice")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install("torch==2.8.0", "torchaudio==2.8.0", "voxcpm==2.0.3", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/models/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .run_commands(f"python -c \"from huggingface_hub import snapshot_download as s; s('{MODEL}')\"")
)


@app.cls(gpu=GPU, image=image, timeout=900, scaledown_window=300, max_containers=1)
class Voice:
    @modal.enter()
    def load(self):
        from voxcpm import VoxCPM

        t = time.time()
        self.model = VoxCPM.from_pretrained(MODEL, load_denoiser=False)
        self.references = {}        # name -> (path, transcript)
        self.dir = Path(tempfile.mkdtemp())
        print(f"[voxcpm2] loaded in {time.time() - t:.1f} s")

    def _wav(self, wav, t) -> dict:
        import soundfile as sf
        sr = self.model.tts_model.sample_rate
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
        return {"wav": buf.getvalue(), "audio_s": round(len(wav) / sr, 2), "took_s": round(time.time() - t, 2)}

    @modal.method()
    def design(self, text: str, description: str) -> dict:
        """A new voice from a description, saying text: its reference clip."""
        t = time.time()
        return self._wav(self.model.generate(text=f"({description}){text}", cfg_value=2.0, inference_timesteps=10), t)

    @modal.method()
    def speak(self, text: str, voice: str, style: str = "", close: bool = False, reference: bytes = b"",
              reference_text: str = "") -> dict:
        """The line in a voice cloned from its reference clip (kept under that name; {need_reference} when a new
        container doesn't know it). style: how to say it, such as "cheerful tone". close: clone from the clip and
        its transcript, nearer that voice, without a style."""
        t = time.time()
        if voice not in self.references:
            if not reference:
                return {"need_reference": True}
            path = self.dir / f"{len(self.references)}.wav"
            path.write_bytes(reference)
            self.references[voice] = (str(path), reference_text)
        path, transcript = self.references[voice]
        if close:
            wav = self.model.generate(text=text, prompt_wav_path=path, prompt_text=transcript,
                                      reference_wav_path=path, cfg_value=2.0, inference_timesteps=10)
        else:
            wav = self.model.generate(text=f"({style}){text}" if style else text, reference_wav_path=path,
                                      cfg_value=2.0, inference_timesteps=10)
        return self._wav(wav, t)


@app.local_entrypoint()
def main(designs: str, out: str = "samples/voice_compare/voxcpm2", gpu: str = GPU, clip: str = ""):
    sys.path.insert(0, str(Path(__file__).parent))
    from qwen3_tts_voice import LINES, MOOD
    personas = json.loads(Path(designs).read_text(encoding="utf-8"))

    voice = Voice.with_options(gpu=gpu)()
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    times = []

    def keep(name, result, **info):
        (out_dir / f"{name}.wav").write_bytes(result["wav"])
        times.append({"clip": name, "audio_s": result["audio_s"], "took_s": result["took_s"], **info})
        print(f"{name}: {result['took_s']} s for {result['audio_s']} s")

    t = time.time()
    for pid, design in personas.items():
        description, ref_text = design["description"], design["text"]
        ref = voice.design.remote(ref_text, description)
        keep(f"{pid}-ref", ref, kind="design")
        for lang, lines in LINES.items():
            for key, mood, text in lines:
                style = MOOD[mood][0 if lang == "en" else 1]
                keep(f"{pid}-{lang}_{key}", voice.speak.remote(text, pid, style, False, ref["wav"], ref_text),
                     kind="clone with mood", style=style)
    if clip:
        reference, words = Path(clip).read_bytes(), Path(clip).with_suffix(".txt").read_text(encoding="utf-8").strip()
        for lang, lines in LINES.items():
            for key, _, text in lines:
                keep(f"clip-{lang}_{key}", voice.speak.remote(text, "clip-ref", "", True, reference, words),
                     kind="close clone of the given clip")
    (out_dir / "timings.json").write_text(json.dumps({"gpu": gpu, "total_s": round(time.time() - t, 1), "clips": times},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
