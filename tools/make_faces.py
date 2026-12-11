"""Demo faces with Z-Image-Turbo (Tongyi-MAI, Apache 2.0, not gated) on a Modal GPU.

    python -m modal run tools/make_faces.py --out <folder> [--seeds 4] [--only tutor,seer]

Each character in FACES gets one image per seed, 1024x1024: the face and shoulders, centred and looking at the camera,
as a talking-head model wants it."""
import json
from pathlib import Path

import modal

MODEL = "Tongyi-MAI/Z-Image-Turbo"
STYLE = ("Photorealistic head-and-shoulders portrait, the person faces the camera directly and looks into the lens, "
         "head centred in the frame with space above the hair, shoulders and upper chest visible, mouth closed in a "
         "relaxed slight smile, eyes open, even soft studio light, sharp focus, plain softly blurred background, "
         "natural skin texture, 85mm photo.")
FACES = {
    "tutor": "A Chinese woman in her early thirties, a language teacher, shoulder-length black hair, a "
             "cream knit cardigan over a white blouse, kind patient expression. Background: a bright "
             "study with bookshelves.",
    "interviewer": "A Black man in his mid forties, a hiring manager, short greying hair and a trimmed "
                   "beard, navy suit jacket over an open-collar light blue shirt, attentive composed "
                   "expression. Background: a modern glass-walled office.",
    "innkeeper": "A burly white man in his fifties, a medieval fantasy innkeeper, ruddy cheeks, a thick "
                 "auburn beard with grey streaks, a linen shirt under a leather apron, cheerful "
                 "expression. Background: a warm candle-lit wooden tavern.",
    "assistant": "A beautiful white woman in her late twenties, a personal assistant, long soft wavy "
                 "light-brown hair, a fitted cream silk blouse, light natural makeup, warm confident "
                 "friendly expression. Background: a bright modern home office with plants.",
    "philosopher": "An Indian man in his early fifties, a philosophy professor, salt-and-pepper hair, a "
                   "neatly trimmed grey-streaked beard, a brown tweed jacket over a dark crew-neck "
                   "sweater, calm thoughtful expression with a hint of amusement. Background: a "
                   "wood-panelled university library.",
    "seer": "A beautiful Chinese woman in her mid twenties, a fortune teller in a Western fantasy world, "
            "long loose wavy dark-brown hair, a thin gold circlet across her forehead set with a single "
            "red gemstone, a violet off-the-shoulder gown with a draped ochre-gold silk shawl, a gold "
            "amulet pendant and round dangling earrings, calm knowing half-smile. Background: a dim "
            "fortune-teller's tent with draped purple fabric and lit candles.",
}

app = modal.App("demo-faces")
cache = modal.Volume.from_name("hf-cache-faces", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.8.0", "diffusers==0.43.0", "transformers>=5", "accelerate",
                      "sentencepiece", "protobuf")
         .env({"HF_HOME": "/cache"}))


@app.function(gpu="L40S", image=image, volumes={"/cache": cache}, timeout=1800)
def make(prompts: dict, seeds: int) -> dict:
    import io

    import torch
    from diffusers import DiffusionPipeline

    pipe = DiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
    cache.commit()
    out = {}
    for name, text in prompts.items():
        for seed in range(seeds):
            im = pipe(f"{text} {STYLE}", height=1024, width=1024, num_inference_steps=9, guidance_scale=0.0,
                      generator=torch.Generator("cuda").manual_seed(seed)).images[0]
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=94)
            out[f"{name}-{seed}.jpg"] = buf.getvalue()
            print("made", name, seed, flush=True)
    return out


@app.local_entrypoint()
def main(out: str, seeds: int = 4, only: str = ""):
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    prompts = {k: v for k, v in FACES.items() if not only or k in only.split(",")}
    for name, data in make.remote(prompts, seeds).items():
        (folder / name).write_bytes(data)
    (folder / "prompts.json").write_text(json.dumps({"model": MODEL, "style": STYLE, "faces": prompts}, indent=2))
    print("wrote", len(prompts) * seeds, "faces to", folder)
