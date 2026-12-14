<div align="center">

  <h1>open-interactive-avatar</h1>

  <p><strong>Self-hosted AI characters for text, voice, and live video calls</strong></p>

  <p><a href="#demo-calls">Watch the demos</a> · <a href="#how-a-video-call-works">How it works</a> · <a href="#run-locally">Run locally</a></p>

</div>

Give a character a persona, a portrait, and a short voice sample. Then open a browser to talk with it in English or Mandarin.

## Demo calls

Unmute a clip to hear about half a minute of conversation. The user’s turns are scripted. All six characters use synthetic portraits and voices.

<table>
<tr>
<td width="50%" valign="top">
<p><b>A Mandarin tutor</b><br>Corrects you by saying your sentence back the right way.</p>
<video src="https://github.com/user-attachments/assets/3f61f977-2758-4786-acbf-c06b14b6d054" controls></video>
</td>
<td width="50%" valign="top">
<p><b>A mock interviewer</b><br>One question at a time, follow-ups, and feedback when you ask.</p>
<video src="https://github.com/user-attachments/assets/323bd113-f5bd-4b87-be87-9d0f8bd2c907" controls></video>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<p><b>A fantasy innkeeper</b><br>A game NPC who trades rumours and never leaves the game.</p>
<video src="https://github.com/user-attachments/assets/7ff25166-7e4d-4c8f-bd70-0a2d5e149497" controls></video>
</td>
<td width="50%" valign="top">
<p><b>A personal assistant</b><br>Talks you through the schedule, tasks and messages in her prompt, and drafts the replies.</p>
<video src="https://github.com/user-attachments/assets/faae9c5c-e3cf-4f7f-9410-e54785765139" controls></video>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<p><b>A philosophy professor</b><br>Argues the other side of whatever you believe.</p>
<video src="https://github.com/user-attachments/assets/7b533e46-9288-4ae4-bd3f-b7b04bae7ccc" controls></video>
</td>
<td width="50%" valign="top">
<p><b>A seer, in Chinese</b><br>A mystery you solve from her visions, one clue at a time.</p>
<video src="https://github.com/user-attachments/assets/7c962bba-24ce-4add-a6df-33331abe664d" controls></video>
</td>
</tr>
</table>

## How a video call works

The face keeps moving while the character listens. When it answers, the system places each spoken segment on the same timeline as the video.

![Six frames from the seer call aligned with its recorded waveform: speech starts on the video frame FlashHead reports. Below it, a component diagram showing how browser input, local chat and speech routing, voice workers, and FlashHead exchange text, audio, and video.](docs/how-it-works.svg)

**Keeping the lips and voice in sync.** FlashHead renders through silence. When speech arrives, the video service inserts it into the audio timeline and returns the frame where it starts. The browser schedules the corresponding audio on its Web Audio clock. If the next frame is late, the picture and voice wait together.

**Speaking while synthesis continues.** The bridge splits a reply into short segments. On the English video-call path, Chatterbox generates each segment in pieces, using the reply’s delivery cue to shape the voice. Incoming pieces are crossfaded at the joins, so FlashHead can animate the first words while the voice worker is still making the rest.

**Sharing the video GPU.** Wan’s VAE preserves facial detail through long pauses. When Chatterbox is busy on the same H100, the balanced preset temporarily switches to the lighter TAEHV decoder. In a 36-second test with three spoken lines, cumulative video stalls fell from **6.2 seconds with Wan throughout to 0.5 seconds with adaptive decoding**. [Measurements and implementation notes](docs/guide.md#video-call-flashhead-modal-gpu)

## Run locally

Install Python and [Ollama](https://ollama.com/) to try text chat with the six included characters. Run these commands from the repository root with Ollama running.

```bash
cp config.example.json config.json
python -m pip install -r requirements.txt
ollama pull qwen3.5:4b
python -m uvicorn backend.server:app --host 127.0.0.1 --port 8001
```

Open [the local app](http://127.0.0.1:8001/app/). On Windows, use `Copy-Item config.example.json config.json` in PowerShell or `copy config.example.json config.json` in Command Prompt. After installing the dependencies and pulling the model, you can use [run-all.cmd](run-all.cmd) to start Ollama and the bridge and open the app.

For local voice calls, add the [Kokoro model files](docs/guide.md#setup). Speech recognition can use CUDA or fall back to a smaller CPU model.

## Deployment and costs

| Mode | What runs where |
| --- | --- |
| **Text chat** | The browser, FastAPI bridge, and Ollama run on your machine. You can configure an OpenAI-compatible endpoint instead. |
| **Local voice calls** | Silero VAD, faster-whisper, and Kokoro run on your machine. |
| **Video and cloned voices** | Deploy FlashHead Pro to your Modal account for video. Chatterbox can share its GPU, as can an optional vLLM chat model on the H100 presets. Qwen3-TTS cloning uses a separate Modal worker. |

Modal bills for each deployed container while it is up, including idle time. An external chat API may add provider charges. The [video deployment guide](docs/guide.md#video-call-flashhead-modal-gpu) covers GPU presets, cold starts, and example costs. The [voice guide](docs/guide.md#voices) covers the separate cloning worker.

## Documentation

- [Set up models and services](docs/guide.md#setup)
- [Create characters](docs/guide.md#characters-personasjson) and [store your assets and keys](docs/guide.md#your-private-folder)
- [Use the app and record a demo](docs/guide.md#using-it)
- [Explore the code layout](docs/guide.md#layout), [bridge API](docs/guide.md#bridge-api), and [configuration](docs/guide.md#config-configjson)
- [Keep personal data out of Git](docs/guide.md#keeping-it-private)

## Responsible use

- Get consent before cloning someone’s voice or animating their likeness. The included demos use synthetic faces and voices.
- Tell people when they are interacting with an AI character. Add that disclosure to your character’s prompt where appropriate.
- Follow applicable labeling rules when publishing generated audio or video.

## Licenses and credits
open-interactive-avatar is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).

The models it runs are downloaded from their own repositories and keep their own licenses:
- **SoulX-FlashHead** (Soul AI Lab), the talking face: see the [SoulX-FlashHead repository](https://github.com/Soul-AILab/SoulX-FlashHead). It also uses facebook/wav2vec2-base-960h, Wan's VAE and TAEHV (madebyollin/taehv): see their model cards and repositories.
- **Qwen3-TTS** (Alibaba's Qwen), the cloned voices and VoiceDesign: Apache 2.0.
- **Chatterbox Multilingual** (Resemble AI), the video call's voice: MIT. Its streaming decoder comes from Chatterbox Turbo: see its model card.
- **Kokoro** (hexgrad), the local voice: Apache 2.0.
- **Whisper** (OpenAI), speech recognition, through faster-whisper: MIT.
- **Silero VAD**, speech detection: MIT.
- **Qwen3.5 and Qwen3.6** (Alibaba's Qwen), the chat models: Apache 2.0.
- **Z-Image-Turbo**, the demo characters' faces: Apache 2.0.
- **VoxCPM2** (OpenBMB) and **CosyVoice 3**, the optional clone engines: Apache 2.0.

The sentence splitter in [backend/text_split.py](backend/text_split.py) is adapted from [dsh-voice-ai-girlfriend](https://github.com/beiyege-01/dsh-voice-ai-girlfriend) (Apache 2.0).
