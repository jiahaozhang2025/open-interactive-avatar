# open-interactive-avatar

Self-hosted characters you text, voice-call and video-call, in English or Chinese: a talking face from one photo, a voice cloned from a short clip, and nothing to pay but GPU time.

<table>
<tr>
<td width="50%" valign="top"><b>A Mandarin tutor</b>: corrects you by saying your sentence back the right way<br><video src="https://github.com/user-attachments/assets/ffb1b07f-a4ff-405d-9176-969d31f1cdd9" controls></video></td>
<td width="50%" valign="top"><b>A mock interviewer</b>: one question at a time, follow-ups, and feedback when you ask<br><video src="https://github.com/user-attachments/assets/7ed13eb1-4884-45bd-9eb2-53cf27e094c2" controls></video></td>
</tr>
<tr>
<td width="50%" valign="top"><b>A fantasy innkeeper</b>: a game NPC who trades rumours and never leaves the game<br><video src="https://github.com/user-attachments/assets/fe3220d3-d8e7-4339-932f-a04c800e1605" controls></video></td>
<td width="50%" valign="top"><b>A personal assistant</b>: knows your day, your tasks and your messages, and drafts the replies<br><video src="https://github.com/user-attachments/assets/36062128-fdc1-451d-8d62-ba4ad442dcc9" controls></video></td>
</tr>
<tr>
<td width="50%" valign="top"><b>A philosophy professor</b>: argues the other side of whatever you believe<br><video src="https://github.com/user-attachments/assets/79c088ce-66fc-4d1c-8900-80884967b61c" controls></video></td>
<td width="50%" valign="top"><b>A seer</b>: a mystery you solve from her visions, one clue at a time<br><video src="https://github.com/user-attachments/assets/be0180f3-8d39-4308-ba9d-653ffdb1cf36" controls></video></td>
</tr>
</table>

Recorded calls with sound (unmute to hear them): the user's side is typed by a script, and nothing is cut. The characters aren't real people: their faces are AI-generated (Z-Image-Turbo) and their voices designed from text (Qwen3-TTS).

## How it works
![How it works: the page in your browser talks to the bridge on your computer, which runs the chat, listening and local voices, and rents a GPU on Modal for the cloned voice and the talking face](docs/how-it-works.svg)

The video call animates one photo into a talking face (SoulX-FlashHead, on a GPU you rent from Modal) that speaks with a voice cloned from a short clip (Qwen3-TTS, Chatterbox) or a local Kokoro voice; the chat runs on a local model through Ollama or on any OpenAI-compatible API, and speech recognition runs locally (Whisper). The only cost is GPU time: about $3.95 an hour for the H100 video container while a call is up (it shuts down a minute after the page closes), and nothing per minute or per seat.

The measurements below were made on a laptop with an 8 GB GPU (RTX 5060): the bridge, the local chat model and Whisper run there, and the cloned voices and the video run on Modal.

The demo conversations are scripted in `demos/*.txt`, the videos are also in `demos/*.mp4`, and `tools/record_demo.py` records them (see Using it).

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

- **The chat model:** Ollama serving `qwen3.5:4b` by default (`llm` in config.json); any OpenAI-compatible API works instead (see Config).
- **Kokoro,** the local voice, needs `kokoro-v1.0.onnx` and `voices-v1.0.bin` in `tts.kokoro_dir`: `models/kokoro/` by default. For Chinese it also needs `kokoro-v1.1-zh.onnx` and `voices-v1.1-zh.bin` from kokoro-onnx's `model-files-v1.1` release, and hexgrad/Kokoro-82M-v1.1-zh's `config.json` saved there as `config-v1.1-zh.json`. Without a model, that language has no voice, and the bridge's log says so.
- **Speech recognition** (the hands-free mic) uses faster-whisper on the GPU; CUDA's libraries come from PyTorch's CUDA wheel, so the bridge's Python needs it. Without CUDA it falls back to a smaller model on the CPU.
- **The cloned voices and the video** are Modal apps you deploy to your own Modal account (`pip install modal`, then `python -m modal setup` once): see Voices and Video call. Without them, text chat and voice calls still work, with each character's Kokoro voice standing in for its cloned one.

Without anything of your own, the app has the four demo characters above.

## Your private folder
Your own characters, their photos and voice clips, and your API keys go in a private folder: `private/` in the repo by default, which git ignores (`private_dir` in config.json, or the `OPEN_AVATAR_PRIVATE` environment variable, names another, as a path from the repo root). Nothing in it is ever committed, and the privacy check (see Keeping it private) keeps it that way.
```
private/
  personas.json              your characters (see Characters); without it the demo characters are read
  photos/                    their pictures, served at /yours/photos/<file>
  voices/                    the clips their voices are cloned from ("voices/x.wav" in personas.json)
  voices/warm.wav, warm.txt  a 5-10 s clip of any one voice and its words: the Qwen3-TTS container warms up on it
  flashhead/default-face.png the face a video call animates for a character without a photo
  secrets/                   API keys, named in config.json as "file:private/secrets/<file>"
  private-terms.txt          words the privacy check also looks for (names, places...), one per line
```

## Using it
The page looks like a messaging app. Your characters are its contacts, each with its own character, history and voice (`personas.json`). The chat is in the middle and the character's picture on the right; a call turns that picture into a call screen or the video.

- **Chats** (the speech bubble on the left) lists them, the latest conversation first; **Contacts** (the people icon) lists the characters. Picking one opens its chat; the name or face in the header opens its profile: its names in both languages, age, region, occupation, signature, a short introduction, and its photos. Tapping one of its photos makes it the character's photo (saved in your `personas.json`), and its next video call animates it.
- **Three ways to talk:**
  - **Text** (any chat): replies show as text only, and no avatar loads.
  - **Voice call** (the phone in the header, on the character's picture or in its profile): replies are said aloud in the character's voice, over a call screen with its photo, and the hands-free mic turns on for the call. Hang up to go back to text; the chat notes how long the call lasted.
  - **Video call** (the camera): the page reloads with the video on the right: FlashHead animating the character's photo (or its `video_face`), speaking its replies. Hanging up reloads the page without it, so nothing of the video (its Modal container) outlives the call.
  - **Ringing:** a call shows *Calling…* until the character can answer at once: its chat model, its voice and the speech recognizer are loaded (`/api/warmup` with `call`), and in a video call the video's first frame is on screen. Only then does the call's clock start. A cold bridge rings 6–15 s; a cloned voice on Modal, or the video's GPU, up to a minute or two cold. It rings at least 3 s, and what the mic hears while it rings isn't sent: the character hasn't picked up.
- **Narration:** a character may add a short action or description in asterisks (*leans back with a smile*); one in brackets, as chat models often write them in Chinese (（轻叹一口气）), is taken as one too. It shows in italics in the chat, and isn't said: in a call it shows on a line of its own at the bottom of the character's pane, from when that reply starts until there has been time to read it, while the voice goes straight on with the spoken lines. The bridge leaves it out of the voice clips (`text_split.speaking`).
- **Send**, or Enter, sends a message (Shift+Enter starts a new line). Each character's conversation is kept in the browser and sent with each message, so it remembers it. **Clear chat history** in Chat info, or **+** above the list, starts it over.
- **Language** (中 or EN on the rail, or **Language** in Chat info): English or Chinese, for the page, the characters' names and profiles, the language they answer in, and the mic's transcription. Switching reloads the page.
- The **mic** button turns on hands-free listening (**Hands-free mic** in Chat info).
  - **How it works:** just talk. What you say is sent as a message once you stop for 0.7 s. The audio stays on this machine: the bridge finds speech with Silero VAD and transcribes it with Whisper large-v3-turbo on the GPU (about 1 GB of VRAM).
  - **Talking over the character:** in Interrupt mode this stops it. While it speaks, half a second of speech is needed, so a cough doesn't cut it off.
  - **Its own voice:** if it leaks from the speakers and the mic picks it up, it is ignored. Headphones avoid the problem entirely.
  - **Timing:** from when you stop talking, the words take about 1 s (0.7 s of silence, then 0.25 s to transcribe).
  - The setting is remembered; the browser asks for the mic once.
- **Interrupt** (the ⚡ button, or **Sending mid-reply** in Chat info): a new message cuts off the reply in progress, whether it is still being written or being said.
- **Queue**: messages are answered in order, and the replies are said one after another.
- The **speech bubble** button (**Speak up when I'm quiet**): when you've been quiet, the character speaks up on its own, about 25 s after its last line and once more about a minute later. Then it waits for you. Each time, the chat model is given one kind of move at random (react to something you said, follow up on it, ask how it's going, share a thought about it, check you're still there...), always about what you were talking about rather than a new topic, and may also let it be. It doesn't speak up while you type or talk, or while the tab is hidden.
- **During a call:** Mic, Stop (while the character speaks), Hang up and Speaker at the bottom of its pane. The panel icon in the header hides or shows the pane. On a phone the pane floats in a corner (tap it to make it bigger), and the back arrow in the header opens the chats and contacts.
- **Video quality** in Chat info picks the video's preset: Best, Balanced (the default) or Fast (see Video call).
- **Light or dark:** the sun or moon at the bottom left, or **Theme** in Chat info (Auto follows the system).
- **Latency:** the browser console logs Send → reply → first voice for every reply (`[latency] …`). `python tools/latency.py` measures a voice call's path through the API.
- **Recording a demo:** `python tools/record_demo.py demos/tutor.txt [--url http://127.0.0.1:8001] [--out demos/tutor.mp4]` opens the page in Edge (or `--browser chrome`), starts that character's video call, types each line of the script once the character has finished speaking, and records the tab's picture and sound into an MP4. A script is `# persona: <id>` and `# lang: en|zh`, then one message per line (`pause 3` waits 3 s). It needs the bridge running, the video's Modal app deployed (billed while it is up), `pip install playwright` (it drives the browser you have, with no download) and ffmpeg.

## Characters (`personas.json`)
Yours are in `personas.json` in your private folder (`private/personas.json`), out of git. Without it the bridge reads `personas.example.json`; `persona.file` in config.json (a path from the repo root) or `OPEN_AVATAR_PERSONAS` names another. The bridge reads the file again whenever it changes, with no restart. A contact that doesn't fit is left out, and the bridge's window says which and why; a file that isn't valid JSON gives no contacts, and the window says where it breaks.

Each entry is a contact (see `personas.example.json`):
- **`id`**, and **`color`**, the background of its initial until it has a photo.
- **`name`** and **`short`**, `{en, zh}`.
- **`profile`**, per language: `age`, `region`, `work`, `status` (its signature) and `intro`.
- **`photo`** (the profile picture) and **`photos`** (its album): `/yours/photos/<file>` for a file in your private `photos/`, `/assets/<file>` for one in the repo's `assets/`, or any URL. A photo that doesn't exist yet is left out, and the page says which files are missing.
- **`video_face`**: the photo the video call animates, if not the `photo` (a square crop of the face works best). Picking a photo in the app drops it, so the video follows the photo. With neither, the video service's default face.
- **`voice`**, per language, as in `voices/<name>/voice.json`:
  - **A cloned voice:** `{"clone": {"reference": "voices/x.wav", "text": "what the clip says"}, "kokoro_voice": "af_heart"}`. The reference path is from the personas file's folder (`private/voices/x.wav` for yours; the demo characters' `assets/voices/x.wav` are from the repo root, where `personas.example.json` is). Give the same clip in both languages: the character then has one voice in English and Chinese. The Kokoro voice speaks for it while its container starts. `"engine"` picks another model for this voice alone (see Voices).
  - **A Kokoro voice alone:** `{"kokoro_voice": "af_heart"}`, or `{"kokoro_voice": "zf_001", "lang": "zh"}` for Chinese.
- **`prompt`**, the character. The bridge adds the reply length, staying in character, how to write a narration, and the language to answer in. Whether the character admits to being an AI is left to its own prompt (the demo characters' prompts say so; the innkeeper's keeps it inside the game). What worked best: describe how the character behaves and talks, as a realistic person, rather than a long list of hobbies and background, which the model then brings up in every other line.

## Voices
Every voice is made on this machine or in a Modal container of your own. None is sent to an online voice service.
- **A cloned voice:** Qwen3-TTS (Alibaba's Qwen, Apache 2.0; the 1.7B Base model) in a Modal container on an A10G, which clones a character from a reference clip, so it has one voice in English and Chinese (`backend/cloud_voice.py`, `tools/talkinghead_modal/qwen3_tts_voice.py`). It speaks voice calls, and a video call's Chinese lines.
  - **Deploy it** with `python -m modal deploy tools/talkinghead_modal/qwen3_tts_voice.py`.
  - **A voice for your character:** `python -m modal run tools/talkinghead_modal/qwen3_tts_voice.py::design --description "Male, 40, a calm, low voice, ..." --text "a line in the character's language" --language en --out private/voices/x.wav` writes a clip designed from a description, by Qwen3-TTS's VoiceDesign model (each run designs a new voice: run it until one fits). Then give the character `{"clone": {"reference": "voices/x.wav", "text": "the line"}, "kokoro_voice": ...}` in both languages of its `voice`. To change the voice later, save a new clip over the old one, saying the same line: the bridge names a voice by what its clip holds, so the new one takes over at once, with nothing cached from the old. A voice designed in one language speaks the other with that language's accent.
  - **No place in the description:** a city or region in it can come out as a regional accent. A voice described as a college student in Shanghai came out speaking Mandarin with a Shanghai accent. The same description, on the same line but asking for 一口标准的普通话，没有任何方言或地方口音 instead, came out clean three times out of three.
  - **The mood** comes from the words: Qwen3-TTS's own package takes no instruction for a clone, so the bridge sends none.
  - **The voice print alone:** the bridge sends the clip without its words, which vLLM-Omni takes as x-vector cloning (`Qwen3.transcript` in `cloud_voice.py`). With the words, the model goes on from the clip as it is said, calmly. A line said quite otherwise (laughing, excited "哇！好开心好开心！", flustered) often came out as someone else: further from the clip, by a speaker-verification model (ECAPA), than other designed voices are, and a few English takes of a voice designed in Chinese came out at a very different pitch. Over 10 lines × 6 takes in two designed voices, in both languages, the emotional lines' similarity to the voice's own plain lines went from 0.72–0.77 to 0.77–0.81 (from 0.52 to 0.72 for the Chinese voice's English), and the worst take's from 0.09–0.60 to 0.51–0.61. Plain lines stay as close to the clip in its own language, a little less in the other (0.66 to 0.57 for that English). Whisper heard the words no worse, and a line takes as long. Calmer punctuation, or a lower sampling temperature, made no difference.
  - **Speed:** about 1 s of the GPU for a 3–6 s line, under vLLM-Omni, which runs the model as vLLM does; the plain `qwen-tts` package took 5–8 s. With the trip from the laptop a short line came back in 0.6 s.
  - **Starting:** from cold the first line came back in 10 s: the container restores a GPU memory snapshot (Modal, in alpha) of vLLM-Omni already started and warmed up, on lines of several lengths in both languages. The first container after a deploy makes that snapshot, in about 3.5 minutes: vLLM-Omni compiles the model (its graphs are kept on the `qwen3-tts-cache` volume, and it gets 900 s to start, not its default 300) and the warm-up compiles the kernels that made a first line take 7–14 s. The warm-up voice is `voices/warm.wav` and `warm.txt` in your private folder, baked into the image at deploy; without them it is skipped. Snapshots are in alpha: once in three cold starts a container didn't restore it and started from scratch, in a few minutes. The bridge starts it when a chat opens, and a call rings until the voice is up (at most 150 s); until then the lines come from the character's Kokoro voice, and the page says a stand-in voice is filling in.
  - **One container** voices every character, each by its clip, which the bridge sends the first time a container hears of it; it shuts down 5 minutes after the last line. It is billed by Modal while it is up, like the video.
  - `::bench --refs DIR` voices the comparison lines in each voice in DIR (`<name>.wav` with its words in `<name>.txt`).
- **The other models,** for a voice with a clip: `tts.clone_engine` picks one for all, and `"engine"` in a voice for that voice alone.
  - `voxcpm2`: VoxCPM2 (OpenBMB, Apache 2.0, 2B, 48 kHz), told each line's mood, on its plain package: about as long as the line on the A10G, and 2.5 minutes to start (`tools/talkinghead_modal/voxcpm2_voice.py`, deployed as `voxcpm2-voice`).
  - `cosyvoice`: CosyVoice 3 (Fun-CosyVoice3-0.5B-2512, Apache 2.0) under vLLM, for Chinese only, told the mood in Chinese ("请用开心的语气说这句话。"): 0.8–1.1 s a line on the A10G, 1–2 minutes to start (`tools/talkinghead_modal/cosyvoice_voice.py`). A voice written as `{"cosyvoice": {"reference", "text"}}` uses it too.
- **Kokoro,** on the CPU: the voice of a character without a clip, and of every character while its container starts. English is Kokoro v1.0. Chinese is its Chinese model (v1.1-zh, 103 voices), a 5 s line in about 1.4 s; misaki turns the text into phonemes, and espeak the English words in it. A voice of your own for the bridge (outside personas.json) is a folder `voices/<name>/voice.json` (see `voices/default/README.txt`).

  | Voice | How it sounds |
  |---|---|
  | zf_048 | slow and soft (3.2 characters a second, 235 Hz) |
  | zf_017 | the brightest (306 Hz) |
  | zf_003 | the lowest (220 Hz), measured |
  | zf_001 | quick (4.6 characters a second) |

  Chinese text in an English voice is said in `tts.kokoro_zh_voice`.
- **Compared** on 2026-11-01: Whisper large-v3-turbo transcribed six test lines in each voice, and this is the share of characters it got wrong. Every voice but CosyVoice's PyTorch run had 嘛 heard as 吗, a few percent of each score.

  | Voice | Wrong |
  |---|---|
  | CosyVoice 3 in PyTorch (H100; first audio 1.6–4.2 s) | 0.8% |
  | CosyVoice 3 on vLLM (H100, A10G, L4) | 2.0% |
  | Kokoro v1.1-zh zf_001, zf_003, zf_032, zf_048 | 3.3% |
  | Edge (online, so not used) | 4.1% |
  | Kokoro v1.1-zh zf_017, zf_079 | 5.1% |
  | Kokoro v1.0's Mandarin voices | 4.7–8.3% (zf_xiaoni 46%) |
- **Compared again** on 2026-11-01: four lines (a greeting, comfort, teasing, excitement) in each Kokoro voice, Qwen3-TTS (plain and on vLLM) and VoxCPM2, both designed from the same descriptions, and one clip cloned by CosyVoice, Qwen3-TTS and VoxCPM2. Whisper heard every line of every model right. By ear Qwen3-TTS was a little better than VoxCPM2.

## Layout
```
backend/
  server.py      the FastAPI app: routes, static files, startup (run as backend.server:app)
  config.py      reads config.json (or config.example.json); PRIVATE, your private folder
  llm.py         chat through an OpenAI-compatible API: history, the mood tag, speaking up, warm-up
  tts.py         voice clips: a cloned voice, or Kokoro on the CPU (English and Chinese), cached in cache/ (the
                 newest 400; clearing a chat deletes that character's)
  cloud_voice.py a voice cloned on a Modal GPU: Qwen3-TTS, VoxCPM2 or CosyVoice (tools/talkinghead_modal/)
  text_split.py  a reply cut into clips, a sentence each, with the narrations taken out
  flashhead.py   the video call: FlashHead Pro on a Modal GPU (tools/talkinghead_modal/flashhead_stream.py)
  listen.py      hands-free listening: Silero VAD finds speech in the mic stream, Whisper transcribes it
  personas.py    the characters (personas.json): their prompts, voices, profiles and photos
frontend/
  index.html, app.css   the page, in a messaging app's style
  js/main.js     sending, the reply's turn (interrupt and queue), the calls, what the controls do
  js/personas.js the characters, from the bridge: names, profiles, faces
  js/i18n.js     the page's words in English and Chinese
  js/avatars.js  the video call (FlashHead) and the voice-only call behind one interface: thinking, speak, stop
  js/voice.js    clips from the bridge, played in order as they become ready
  js/chat.js     the messages as bubbles, and each character's history (localStorage)
  js/ui.js       the page around the chat: the chats and contacts, the profile, the pane, Chat info, the theme
  js/mic.js, js/api.js, js/prefs.js
personas.example.json      the demo characters, read when you have no personas.json
assets/faces/, assets/voices/   the demo characters' faces and voice clips (synthetic)
demos/*.txt                the demo conversations, for tools/record_demo.py
voices/<name>/voice.json   a voice: {"kokoro_voice": "af_heart"}, see voices/default/README.txt
tools/talkinghead_modal/   the Modal apps: FlashHead (with Chatterbox and the cloud chat model), Qwen3-TTS, VoxCPM2,
                           CosyVoice
tools/latency.py           Send-to-first-voice latency of a voice call
tools/record_demo.py       records a video call from a script, as an MP4
tools/privacy_check.py     keeps personal things out of git (the pre-commit hook in tools/git-hooks/)
```

## Bridge API
| | |
|---|---|
| `GET /api/health` | what is configured and ready, and `restart`: the bridge's code and `config.json` files that changed since it started (the page then asks you to restart it) |
| `GET /api/voices` | the voices in `voices/` |
| `GET /api/personas` | the characters in `personas.json`: everything but their prompts, only the photos that exist, and `problems`: the files a character names that aren't there |
| `POST /api/warmup` `{acting, persona, language, call}` | loads the chat model before the first message, and starts the character's voice if it runs on Modal. The page calls it when a chat opens and when a call begins (`call`: `voice` or `video`); with `call` it returns once the voice and the speech recognizer are ready too, and the call rings until then. |
| `POST /api/chat` `{text, history, acting, persona, language}` | `{reply, acting, segments, pauses, cues, engine}`, in that character (`persona`, an id; none: `llm.system_prompt`) and `language` (`en` or `zh`). `segments`: the spoken words in clips, a sentence each, without the reply's narrations; `pauses`: the seconds of quiet before each, 0.2 s after a sentence and, for a narration between the words, 0.4 s for *smiles* up to 1.6 s for a long one; `cues`: the narration before each clip's words, which sets how they are said in a video call; `engine`: the model that wrote it. `history` is the earlier messages, as `{role, content}`. `acting` asks for the reply's mood, which sets the voice's emotion in a video call. (`moods` and `motions` are for an avatar with its own set of moods, or one that acts out movements; the page's avatars don't send them.) |
| `POST /api/speak_up` `{history, quiet_s, acting, persona, language}` | the same, or `{reply: null}`: a line the character says on its own after the user has been quiet |
| `POST /api/tts` `{text, voice, acting}` | one clip, as WAV: a cloned voice (Qwen3-TTS), or Kokoro; a model that can be told a mood (VoxCPM2, CosyVoice) says it in `acting`'s. When a cloned voice's line comes in its Kokoro voice instead, the `X-Stand-In` header says why: `starting`, `missing <clip>`, or what failed. Clips are voiced one at a time; one the page stops waiting for (the reply was cut off) is dropped, not voiced ahead of the next reply's. |
| `POST /api/photo` `{persona, photo}` | the character's public entry, with that photo (its photo or one in its album) as its `photo`, written to your `personas.json` (its `video_face` dropped, so its video call animates the photo too). Refused for `personas.example.json`. |
| `POST /api/forget` `{persona}` | `{deleted}`: deletes the clips cached of the character's lines (`cache/`), in each of its voices. The page calls it when you clear the chat. |
| `WS /api/listen?language=zh` | hands-free listening, in that language (else `listen.language`): the page streams the mic (16 kHz int16) and says when the character is speaking; the bridge sends `speech` when you start talking and `text` when you stop |
| `WS /api/video/live?preset=best&persona=<id>` | the character's continuous video while the page is open, animating its `video_face` or `photo`: the page sends replies and its playhead, the bridge sends each clip with the frame it starts on, and the frames |

Static files: the page at `/app/`, `assets/` at `/assets/`, and your private `photos/` at `/yours/photos/` (only that folder of your private one: never `personas.json` or `secrets/`).

## Config (`config.json`)
- **`private_dir`:** your private folder (see above), a path from the repo root; `private` by default.
- **`llm`:** `provider`, `base_url`, `model` (`qwen3.5:4b` on Ollama by default), `api_key`, `temperature`, `max_tokens`, `timeout_sec`, `history_messages` (how many earlier messages each one takes along, default 12), `system_prompt` (for a chat with no character), `reasoning_effort`.
  - **`api_key`:** empty for Ollama. `file:private/secrets/<name>.txt` reads the key from a file (a path from the repo root, or an absolute one), and `env:<NAME>` from an environment variable, so it isn't in config.json.
  - **`reasoning_effort`:** sent when set. `"none"` stops a thinking model from thinking first, which took a Qwen 3.5 reply from 0.5 s to over 20 s. The cloud model doesn't inherit it.
  - **Any OpenAI-compatible API** works, such as Groq, OpenAI or DeepSeek.
  - **Use `127.0.0.1`, not `localhost`:** on Windows `localhost` may try IPv6 first, and each request waited about 2 s for that to fail. The bridge also rewrites it.
- **`tts`:**
  - `kokoro_dir`, `kokoro_voice` and `kokoro_threads`: 8 threads were faster than all 24.
  - `kokoro_zh_voice`: the voice for Chinese text in a voice that has no Chinese (`zf_001`).
  - `clone_engine`: the model for cloned voices (`qwen3`; see Voices).
  - `cache_clips`: how many of the newest clips `cache/` keeps (400).
- **`persona`:** `default_voice`, `file` (another personas file, from the repo root), and `segment_chars`, the longest first clip, in English characters (48, about 3.5 s of speech).
  - **CJK:** a Chinese, Japanese or Korean character counts as three, since a voice says about 4.5 a second rather than 13.
  - **A clip per sentence:** each sentence is a clip of its own, with 0.2 s of quiet before it (`SENTENCE_PAUSE` in `backend/text_split.py`), and a very short one ("Oh.") goes with the next. Each clip is voiced on its own and its tune starts over, as it should at a sentence's end. So only a sentence too long for its clip is cut: the first clip, so the voice starts sooner, and any longer than three times `segment_chars` (about 10 s). Before, every clip was at most 48, and most long sentences were heard as two.
  - **In a video call** the pieces of a cut sentence are joined again, since Chatterbox streams and starts as soon however long the line is.
- **`cloud`:** settings for the video call.
  - `voice`: `chatterbox` (as in config.example.json) voices the lines in the video's GPU container, with the reply's mood and in the timbre of the character's own voice; `kokoro` (the default without a `cloud` section) voices them through the bridge, in the character's own voice.
  - `voice_zh`: for Chinese lines, `persona` (default) voices them in the character's own voice from `personas.json` (Qwen3-TTS), which sounds much better than Chatterbox's Chinese; `chatterbox` voices them in the video's container like the rest.
  - `llm`: only the settings that differ from `llm`.
    - `{"provider": "modal", "model": "<Hugging Face repo>"}` (in config.example.json: Qwen/Qwen3.6-35B-A3B-FP8) serves that model in the video's GPU container, on the H100 presets. On `fast`, and until the model is up, the local chat model answers.
    - `{"base_url": "...", "model": "...", "api_key": "file:private/secrets/<name>.txt"}` uses any other OpenAI-compatible API for every video call.
    - Leave it empty `{}` to use the local chat model.
- **`persona_llm`:** a chat model of their own for some characters, in every chat and call (text, voice, video), instead of `llm` and `cloud.llm`: `{"personas": ["<id>", ...], "llm": {…}}`, where `llm` holds only the settings that differ from `llm`, as in `cloud.llm` (a larger hosted model for some characters, say). `/api/health` lists it as `persona`. When every character has one, the video's container doesn't load its own chat model. If it fails (no credits, no network), the chat shows the error; no other model answers for that character.
- **`listen`:**
  - `model`: the faster-whisper model, `large-v3-turbo` by default.
  - `device`: `cuda` (default) or `cpu`.
  - `cpu_model`: the model used on the CPU if CUDA can't load (`small`).
  - `language`: `en` by default, `zh` for Chinese, or `""` to detect it each time, which doubles the time. The page sends its own language with each connection.
  - `threads`: CPU threads.
  - `start_ms`, `start_ms_while_speaking`, `end_ms`: how much speech starts an utterance (250 ms, or 500 ms while the character speaks) and how much silence ends it (700 ms).
  - **Measured on the laptop** with a 5 s English line and a 7 s Chinese one (with noise added):
    - `large-v3-turbo` on the GPU: 0.25 s, word for word in both.
    - On the CPU: `base` took 0.35 s and garbled the Chinese, and `small` took 1.1 s and still got a word wrong. `large-v3-turbo` took about 9 s.
  - **Made-up lines:** given a cough or a click, Whisper writes the subtitle credits of the videos it learnt from ("请不吝点赞 订阅 转发", "Thanks for watching", a lone "you"). large-v3-turbo can't tell they aren't speech, so the bridge drops them by their words.
- **`privacy_check`:** `{"also": ["../somewhere", ...]}`, more private folders the privacy check reads terms from (see Keeping it private).

## Latency, Send to first voice
Measured on 2026-10-30 with `tools/latency.py`, median of 5 replies per run, with another program using most of the GPU, which slowed the chat model from 0.12 s to 0.5–0.8 s a reply. These numbers are with qwen2.5:3b.

| Path | Before | After |
|---|---|---|
| Voice clips only | 5.80 s (Edge) | 1.25–1.51 s (Kokoro) |

What changed:
- **The chat model:** reaching it through `127.0.0.1` saves about 2 s per message. A whole reply now takes 0.1–0.5 s, depending on how busy the GPU is.
- **Clips:** Kokoro makes a clip locally in about 0.5 s. Edge took anywhere from 0.4 s to 8 s.
- **Warm-up:** the first reply after a page load no longer pays for loading the model.

The reply isn't streamed token by token. Streaming would save at most about 0.2 s now.

These are voice calls with local clips. A video call with a cloned voice takes about 4 s from Send to the first word (see Video call, Latency).

**Chat model (2026-10-31):** the default local model is the official `qwen3.5:4b` on Ollama, fully on the GPU, which adds about 0.4 s a reply over qwen2.5:3b. Models run through `Llm` with one character:

| Model | Seconds per reply | What it's like |
|---|---|---|
| qwen2.5:3b | 0.16–0.19 | Tagged almost every line "thoughtful". |
| **qwen3.5:4b** (the default) | **0.57** | Good. |
| qwen3.5:9b | 1.1 | Doesn't fit in 8 GB: partly on the CPU. |
| gemma4:e4b | 0.3–6.6 | Answered Chinese in English. |

## Video call: FlashHead (Modal GPU)
SoulX-FlashHead Pro (1.3B) animates the character's photo (its `video_face`, else its `photo`; the service's default face without either) into 512x512 video at 25 fps, on a GPU rented from Modal (`backend/flashhead.py`). The bridge sends the photo when the call starts, and the container switches faces when the photo changes. The Modal app is `tools/talkinghead_modal/flashhead_stream.py`; deploy it with `python -m modal deploy tools/talkinghead_modal/flashhead_stream.py` (it bakes in `flashhead/default-face.png` from your private folder if there is one, else a plain grey face).

- **Presets** (**Video quality** in Chat info):

  | Preset | GPU | Decoder | Per 1.12 s chunk | Cost |
  |---|---|---|---|---|
  | `best` | H100 | Wan's VAE decoder, 4 steps | about 0.8 s | about $3.95 an hour |
  | `balanced` (default) | H100 | Wan's, or the tiny one (TAEHV) while Chatterbox voices a line; 4 steps | 0.4–0.8 s | about $3.95 an hour |
  | `fast` | L40S | the tiny one, 2 steps | about 0.7 s | about $1.95 an hour |

- **One continuous video:**
  - While the page is open, the model runs on a timeline of silence, so between replies the face keeps moving: small head movements and blinks.
  - Each clip of a reply is written into that timeline at the next chunk, and the model reports the frame it starts on. The page starts the voice on that frame.
  - If a frame is late, the page holds both the picture and the voice, so they can't drift apart (checked: 0 frames of lag between mouth and voice).
  - Frames are made about 1.5 s ahead of what is shown, and an interrupt skips to the first silent frame.
- **What it takes in:** the photo, the audio, and its own last few frames. There is no text prompt, so it can't be told a mood; its face follows the voice.
- **Sharpness in silence** (2026-11-01): each chunk continues from the last 5 frames of the one before, decoded to pixels and encoded again. With Wan's tiny stand-in decoder (TAEHV), that round trip lost a little each chunk. While the character talks the motion redraws the face; in silence it smeared after about 20 s, and by 30–45 s it had broken into blotches, until the next line. Wan's own decoder (`best`) kept it: over 2 minutes of silence at most a passing tint, gone by itself. But on `best` the video stalled 6.2 s in 36 while Chatterbox voiced lines on the same GPU.
  - **So `balanced` uses Wan's decoder for every chunk except those made while Chatterbox is voicing a line** (`_live_chunk`): silence, and lines voiced elsewhere (Chinese, in the character's own voice), are decoded as on `best`. With Chatterbox voicing three lines the video stalled 0.5 s in 36, as before.
  - **Warm-up:** Wan's decoder has to be compiled on several clip lengths, as `best` does. Compiled for the live window's single shape only, it drew blotches on the lips in silence.
- **The voice** (`cloud.voice: chatterbox`):
  - **The model:** Chatterbox Multilingual (Resemble AI, 0.5B; English, Chinese and 21 more languages) runs in the same GPU container, in its own Python, because it needs torch 2.6 and FlashHead needs 2.7 (`tools/talkinghead_modal/voice_worker.py`).
  - **The mood:** the chat model's mood for each reply sets how emotional the voice sounds (Chatterbox's `exaggeration`), and FlashHead's face follows that voice. The words after a narration that says how the character feels (*laughs*, *sighs*, *whispers*) are said with that feeling instead (`ACTION_STRENGTH` in `backend/flashhead.py`). The bridge's style rules also ask for feeling in the words themselves ("haha", "mm..."), since that is all the voice hears.
  - **The timbre:** cloned from the character's own voice reading a few sentences (`REFERENCE_TEXT`), sent once per call.
  - **Streaming:** each segment is voiced in pieces of about a second at first, then growing (half of what came before), sent while the rest is still being made.
    - **The video:** the pieces go end to end on the video's timeline. While a line is still coming, the video waits for its next piece before making the frames where that piece goes, as long as it can afford to; otherwise those frames would come out silent, leaving a gap.
    - **The page:** it schedules the pieces back to back on one Web Audio clock, and the video follows that clock.
    - **Decoder:** the pieces are decoded by Chatterbox Turbo's distilled decoder (2 steps instead of 10). It decodes the same speech tokens, about 0.07 s per piece instead of 0.3 s.
    - **Joins:** each piece re-decodes the line so far and sends only the new audio, crossfaded over 160 ms into the piece before, as in CosyVoice 2. Chatterbox's watermark (Perth) used to be put on each piece alone, so it started over at every join, which may be what was heard about once a second; it is now made over each piece with 0.24 s of the one before and 0.12 s of what comes after (held back for it). Measured on one 10 s line (H100): no join stands out as a click, with or without the watermark, and growing pieces make 5 joins instead of 8.
    - **Measured alone on an H100:** the first piece is ready in 0.21–0.35 s. Each further second of speech takes 0.30–0.34 s to make.
    - **Measured on `balanced`, with the video running:** the first piece was ready in 0.22–0.62 s in the voice worker. All pieces and clips joined with no gaps, and the video stalled 0.2–0.6 s per 37 s test.
    - **Where the time goes now:** the voice is placed on the timeline between video chunks, which can add up to 0.4 s, and the video runs about 1.3 s ahead of what the page shows. That lead is now most of the wait after the reply is written.
  - **Speed-ups to Chatterbox's speech-token loop:**
    - **CUDA graph:** each token's step is replayed from a CUDA graph over a fixed-size cache.
    - **Attention:** SDPA attention everywhere except the three layers the babble check reads.
    - **Result:** 8 ms per token instead of 14–20, with the same tokens for the same seed. A whole 5.5 s line now takes 1.8 s.
  - **Measured on an H100, before streaming and these speed-ups:**
    - **Alone:** Chatterbox voiced a 4–5 s line in 2.1–2.6 s, about twice real time.
    - **On `balanced`:** 2.5 s per line with no video stalls. Send to the first word took 4.7 s in the browser, against 3.4–3.9 s with Kokoro.
    - **On `best`:** FlashHead and the voice can't share the GPU. Lines took 4.8–5.3 s, and the video stalled for 5.8 s out of 27.
    - **`fast`** (L40S) is untested with Chatterbox.
  - **Patches to Chatterbox 0.1.7 in `voice_worker.py`:**
    - Ids outside the speech codebook are dropped before decoding. The multilingual model didn't drop them, and a bad line crashed the GPU.
    - The babble check's attention hooks are removed after each line. Before, they piled up and every line voiced made the next one slower.
    - Its streaming flag (`finalize=False`) trims the encoding but not its mask, and fails. Streaming decodes with `finalize=True` and drops the last 3 tokens' frames itself.
    - Each line is capped at about 1.6 times its expected length, so a line that goes wrong (mostly very short or Chinese ones) can't babble for 40 s.
    - A worker that hits a CUDA error is replaced.
  - Set `cloud.voice` to `kokoro` for the quicker, flat local voice.
  - **Chinese:** Chinese lines are voiced in the character's own voice instead (`cloud.voice_zh`: Qwen3-TTS, see Voices), in its own container, and sent into the video whole. Chatterbox's Chinese sounded much worse.
- **Cost:** Modal bills a container by the second while it is up, busy or idle, so the idle video costs nothing beyond keeping the GPU. An H100 (`best`, `balanced`) is about $3.95 an hour, an L40S (`fast`) about $1.95. There is at most one container per preset. The voice and chat model share that GPU, so they add nothing to the bill. (The Qwen3-TTS container for cloned voices is a separate A10G, billed while it is up.)
- **When it stops:**
  - The page pauses the video when the tab has been hidden for 2 minutes, or when nobody has typed or clicked for 3 minutes. The container then shuts down 5 minutes later unless the video resumes; resuming while it is still up takes about 2 s.
  - When the page closes, the bridge shuts the container down after 1 minute (also when it closes during a cold start), and at once when the bridge itself is stopped.
  - **A cold start** takes 1–3 minutes: Modal has to find a free H100, then the model loads and compiles (its compile cache is kept on the `flashhead-compile-cache` volume).
- **Latency:**
  - **Before streaming,** with Kokoro voicing the lines, Send to first voice took 3.4–3.9 s on `balanced`. Most of that was waiting for the next chunk on the timeline.
  - **Now,** in the demo recordings (16 replies on `balanced`, the chat model in the container, Chatterbox voicing English and Qwen3-TTS Chinese), Send to first voice took 3.0–4.5 s, about 4 s typically. The parts:
    - **The reply:** 0.5–1.3 s from the chat model in the container (about 0.5 s from the local one).
    - **The first piece of voice:** 0.2–0.6 s after that.
    - **Placing it on the timeline:** up to 0.4 s.
    - **The video's lead:** about 1.3 s, as the video runs ahead of what the page shows.
  - **To measure it,** read the `[latency]` lines the page logs in the browser console for each reply.
- **The chat model in the container** (`cloud.llm` with `provider: modal`):
  - **The model:** Qwen3.6-35B-A3B in FP8 (Alibaba, April 2026, Apache 2.0; English, Chinese and more). It is a mixture of experts: it uses about 3B of its 35B parameters per word, so it is about as fast as a 3B model and takes little GPU time from the video and voice.
  - **How it runs:** vLLM 0.32 serves it in the same container, in its own Python, because it needs Python 3.12 and torch 2.13 (class `Chat` in `flashhead_stream.py`). It runs text only, with "thinking" off and Qwen's sampling settings for chat.
  - **Memory:** 33.3 GB of weights plus a fixed 4 GB cache. With the video and voice that comes to 57 of the H100's 80 GB. The L40S of `fast` has no room for it, so `fast` uses the local model.
  - **How the bridge reaches it:** each container opens a tunnel (HTTPS) to its model, with a key made for that container. The live call hands the address and key to the bridge, never to the page. The container logs don't contain the messages.
  - **Until it is up, or if it fails,** the local chat model answers. The reply's `engine` says which model wrote it.
  - **Start-up:** the model is up about 3.5 minutes after the page opens, about 2.5 minutes after the video. During those minutes the local model answers, and the video stalled for about 6 s while the model loaded. The weights (37.5 GB) are kept on the Modal Volume `avatar-llm`, so only the first container downloads them.
  - **Measured on `balanced`:**
    - **A reply:** 1.4 s, with its mood, in English and Chinese.
    - **The first English clip:** voiced 1.7–2.1 s after that.
    - **A Chinese reply:** its first clip is voiced in 2.0 s. It used to take 5.7 s, when a whole 43-character reply went out as one clip.
    - **Pauses between clips:** before streaming, a short first clip meant a pause after it, because the next clip took longer to voice than the first took to say: 0.9 s after "Wait, you got me a cake?" and 1.6 s after "你居然用中文问？". Streamed, the clips join with no gap.
    - **Video stalls while chatting:** 1.4 s over three exchanges in about 40 s. Before the chat model there were none.
  - **Another model:** set `cloud.llm.model` to another Hugging Face repo, or to a folder on the Volume (`/llm/models/...`). It has to fit in about 40 GB, so FP8 or 4-bit for a 35B. A 35B in BF16 (70 GB) doesn't fit. Alternatives: Qwen3.5/3.6-27B (dense, stronger at roleplay but about 9 times the compute per word), or a 9B.
- **Test** a preset end to end with `python -m backend.flashhead [best|balanced|fast] [--chatterbox | --chat] [--face photo.png] [--voice name]`.
  - **Without a flag:** a recorded line, a pause, then the line again.
  - **With `--chatterbox`:** three lines in different moods, the last a long Chinese one, voiced in the container. For a line in several clips it reports any silence between them. This needs the bridge running on :8001 for the voice's reference clip.
  - **With `--chat`:** waits until the container's chat model is up, then sends four messages: an apology, a gift, a question in Chinese and a request for a joke. The replies are voiced in the container, and it reports reply times and video stalls while chatting.
  - **Output:** it writes `staging/talkinghead-test/live_<preset>[_chatterbox|_chat].mp4` and reports stalls and timings.

## Keeping it private
Your characters and everything about them live in your private folder, never in the repo. To keep it that way:
- **The pre-commit hook** runs `tools/privacy_check.py` on what a commit adds, and stops it on:
  - **a private term:** your characters' ids, names and short names, read from your private `personas.json`, and the lines of `private-terms.txt` next to it (matched as whole words, ignoring case);
  - **your home folder's path or your git email;**
  - **a private file:** anything under `private/`, `personas.json`, `config.json`, `secrets/`, `assets/voices/yours/`, or a key-like name;
  - **an image, audio, video or model file, or a file over 2 MB.**

  Turn it on once per clone: `git config core.hooksPath tools/git-hooks`.
- **More private folders:** if you keep characters elsewhere too, list those folders in config.json as `"privacy_check": {"also": ["../somewhere"]}` (paths from the repo root, or absolute). Each one's `personas.json` and `private-terms.txt` are read for terms as well.
- **A file that belongs** (the demo characters' faces and voices, a sample model): name it in `tools/privacy_allow.txt`, after looking at it. A line that only looks like a private term (a common word that is also one of your characters' names): end it with a `privacy-ok` comment.
- **The whole tree:** `python tools/privacy_check.py --all`.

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
