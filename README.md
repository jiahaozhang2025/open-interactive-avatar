# open-interactive-avatar

Self-hosted characters you text, voice-call and video-call, in English or Chinese: a talking face from one photo, a voice cloned from a short clip, and nothing to pay but GPU time.

<table>
<tr>
<td width="50%" valign="top"><b>A Mandarin tutor</b>: corrects you by saying your sentence back the right way<br><video src="https://github.com/user-attachments/assets/01ed9d69-9b05-4d0a-9096-3486653ffbca" controls></video></td>
<td width="50%" valign="top"><b>A mock interviewer</b>: one question at a time, follow-ups, and feedback when you ask<br><video src="https://github.com/user-attachments/assets/f29c54c4-0f1a-4c15-85a7-b5881614b61f" controls></video></td>
</tr>
<tr>
<td width="50%" valign="top"><b>A fantasy innkeeper</b>: a game NPC who trades rumours and never leaves the game<br><video src="https://github.com/user-attachments/assets/70627bb8-3b4b-4fe4-9ca2-767be6ad01ca" controls></video></td>
<td width="50%" valign="top"><b>A personal assistant</b>: knows your day, your tasks and your messages, and drafts the replies<br><video src="https://github.com/user-attachments/assets/c1a3b6ff-e192-447a-bc17-4b3d0e9a110a" controls></video></td>
</tr>
<tr>
<td width="50%" valign="top"><b>A philosophy professor</b>: argues the other side of whatever you believe<br><video src="https://github.com/user-attachments/assets/f97a4635-9a84-484f-a374-35ec47e2198b" controls></video></td>
<td width="50%" valign="top"><b>A seer, in Chinese</b>: a mystery you solve from her visions, one clue at a time<br><video src="https://github.com/user-attachments/assets/035a247f-c11a-4b74-85ed-97c1c1dda6ee" controls></video></td>
</tr>
</table>

Recorded calls with sound (unmute to hear them): the user's side is typed by a script. Nothing is cut but two waits: the professor's first 6 seconds, while his video settled, and 14 seconds before the seer's last reply. The characters aren't real people: their faces are AI-generated (Z-Image-Turbo) and their voices designed from text (Qwen3-TTS).

## How it works
![How it works: the page in your browser talks to the bridge on your computer, which runs the chat, listening and local voices, and rents a GPU on Modal for the cloned voice and the talking face](docs/how-it-works.svg)

The video call animates one photo into a talking face (SoulX-FlashHead, on a GPU you rent from Modal) that speaks with a voice cloned from a short clip (Qwen3-TTS, Chatterbox) or a local Kokoro voice; the chat runs on a local model through Ollama or on any OpenAI-compatible API, and speech recognition runs locally (Whisper). The only cost is GPU time: about $3.95 an hour for the H100 video container while a call is up (it shuts down a minute after the page closes), and nothing per minute or per seat.

## Use cases
- **Language speaking practice:** talk out loud with a patient partner who corrects you in passing.
- **Interview and roleplay training:** rehearse an interview, a sales call or a difficult conversation, then ask for feedback.
- **Debate and thinking practice:** argue a position against someone who takes the other side, fairly.
- **Game NPCs and roleplay:** a character with its own world, knowledge and voice that players talk to, or a mystery they solve by talking.
- **A personal assistant with a face:** one that knows your schedule, tasks and messages from what you give it.

## Run
```
copy config.example.json config.json
pip install -r requirements.txt
ollama pull qwen3.5:4b
python -m uvicorn backend.server:app --host 127.0.0.1 --port 8001
```
(`cp` instead of `copy` on macOS or Linux.) Then open http://127.0.0.1:8001/app/. `run.cmd` does the same on Windows. `run-all.cmd` also starts Ollama if it isn't running, then opens the browser.

It runs with only Ollama; the cloned voices and the video are Modal apps you deploy yourself. What each part needs: [Setup](docs/guide.md#setup).

Without anything of your own, the app has the six demo characters above.

## More
The [guide](docs/guide.md) has the rest:
- [Setup](docs/guide.md#setup): what the chat model, the voices, speech recognition and the video need
- [Your private folder](docs/guide.md#your-private-folder): where your own characters, photos, voices and keys go, out of git
- [Using it](docs/guide.md#using-it): the page: chats, voice and video calls, the hands-free mic, recording a demo
- [Characters](docs/guide.md#characters-personasjson): how a character is written
- [Voices](docs/guide.md#voices): cloning and designing voices, and how the models compared
- [Layout](docs/guide.md#layout): where the code is
- [Bridge API](docs/guide.md#bridge-api): the bridge's routes
- [Config](docs/guide.md#config-configjson): every setting
- [Latency, Send to first voice](docs/guide.md#latency-send-to-first-voice): measurements
- [Video call: FlashHead (Modal GPU)](docs/guide.md#video-call-flashhead-modal-gpu): the talking face, its voice and chat model on the GPU, cost and latency
- [Keeping it private](docs/guide.md#keeping-it-private): the privacy check and the pre-commit hook

## Responsible use
- **Consent:** only clone the voice, or animate the photo, of someone who has agreed to it. A voice clip and one photo are enough to make a convincing likeness.
- **The demo assets are synthetic:** the demo characters' faces are AI-generated and their voices designed from text descriptions; they aren't anyone's likeness or voice.
- **Say it's an AI:** a character that talks to people who may not know (a front desk, a kiosk, an assistant) should say it is an AI when asked. The demo characters outside a game do; their prompts tell them to. The bridge doesn't add this for you, so put it in the character's prompt.
- **Labelling:** laws on AI-generated content, such as China's rules on labelling AI-generated synthetic content and similar rules elsewhere, may require you to label video or audio from this that you publish.

## Licenses and credits
open-interactive-avatar is licensed under the Apache License 2.0 (see `LICENSE`).

The models it runs are downloaded from their own repositories and keep their own licenses:
- **SoulX-FlashHead** (Soul AI Lab), the talking face: see its repository, https://github.com/Soul-AILab/SoulX-FlashHead. It also uses facebook/wav2vec2-base-960h, Wan's VAE and TAEHV (madebyollin/taehv): see their model cards and repositories.
- **Qwen3-TTS** (Alibaba's Qwen), the cloned voices and VoiceDesign: Apache 2.0.
- **Chatterbox Multilingual** (Resemble AI), the video call's voice: MIT. Its streaming decoder comes from Chatterbox Turbo: see its model card.
- **Kokoro** (hexgrad), the local voice: Apache 2.0.
- **Whisper** (OpenAI), speech recognition, through faster-whisper: MIT.
- **Silero VAD**, speech detection: MIT.
- **Qwen3.5 and Qwen3.6** (Alibaba's Qwen), the chat models: Apache 2.0.
- **Z-Image-Turbo**, the demo characters' faces: Apache 2.0.
- **VoxCPM2** (OpenBMB) and **CosyVoice 3**, the optional clone engines: Apache 2.0.

The sentence splitter in `backend/text_split.py` is adapted from dsh-voice-ai-girlfriend (https://github.com/beiyege-01/dsh-voice-ai-girlfriend, Apache 2.0).
