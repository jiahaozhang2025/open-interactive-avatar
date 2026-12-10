Put a voice here: one folder per voice, the folder name is the voice name. Only voice.json is read.

  voices/myvoice/voice.json  ->  {"kokoro_voice": "af_heart"}

- kokoro_voice: a Kokoro-82M voice, made locally on the CPU (af_heart, af_bella, bf_emma, af_nicole, ...).
  Optional: "kokoro_speed" (1.0) and "lang" ("en-us").
- "lang": "zh" makes it a Chinese voice, from Kokoro's Chinese model (v1.1-zh): kokoro_voice is then one of its
  voices (zf_001 ... zf_099 for women, zm_009 ... zm_100 for men).

Everything is made on this machine; no voice is sent to an online service. A persona's voices are in
personas.json instead, where they can also be cloned from a clip on a Modal GPU (Qwen3-TTS; see the README).
