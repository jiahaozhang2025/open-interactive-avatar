// The avatar of a persona's video call, on the stage, which shows the character and speaks their replies: FlashHead
// Pro talking-head video of their photo from a Modal GPU (/api/video/live, backend/flashhead.py), one continuous
// video while the page is open, each reply's voice written into it; preset in #videoPreset. The photo is the
// persona's video_face, else its photo (personas.json). If it fails to load, the voice goes on alone, as in a voice
// call (voiceOnly, which text chats and voice calls use too).
//
// Every avatar: {name, tier, acting, thinking(), listening(), idle(), speak(chat, voice, signal, hooks), stop()},
// where speak resolves once the reply has been heard or the signal aborts it. tier: which chat model answers
// (the bridge's "llm", or "cloud.llm" for the video); acting: the reply comes with a mood.
import * as api from './api.js';
import { t } from './i18n.js';
import { pref, setPref } from './prefs.js';
import { playClips } from './voice.js';

const VIDEO_FPS = 25;
const VIDEO_QUIET_MS = 3 * 60_000;   // no one has typed or clicked for this long: pause the video (the GPU stops 5 min later)
const VIDEO_HIDDEN_MS = 2 * 60_000;  // ... or the tab has been hidden this long (another tab, or a window over Chrome's)

// A line came in the character's stand-in voice (Kokoro) though they have a cloned one: why ("starting" while its container
// starts, "missing <clip>", or what failed). main.js tells you, once for each reason.
const standIn = (why) => { if (why) window.dispatchEvent(new CustomEvent('stand-in', { detail: why })); };

// the voice alone: clips from /api/tts
export const voiceOnly = {
  name: 'none', tier: 'local', acting: false,
  thinking() {}, listening() {}, idle() {}, stop() {},
  speak(chat, voice, signal, hooks) {
    return playClips(chat.segments, { ...hooks, synth: (text, s) => ttsClip(text, voice, s) }, signal, chat.pauses);
  },
};

// persona: whose video call (their id and face); voice: theirs, for the video's voice clone
export async function initAvatar(stage, caption, persona, voice) {
  try {
    const avatar = await loadVideo(stage, caption, { persona, voice });
    stage.classList.add('video');
    return avatar;
  } catch (err) {
    console.warn('[avatar] video unavailable:', err.message);
    caption(t('avatarFailed'));
    return voiceOnly;
  }
}

// One continuous video from the bridge's WebSocket. Frames are numbered on the model's timeline (frame n is n/25 s
// into it), and each clip of a reply arrives with the frame its voice starts on. The page shows frame P: P runs
// on the wall clock, or on the voice's clock while they speak, and holds when the next frame hasn't arrived (the
// voice waits too), so voice and mouth can't drift apart. Between replies they keep moving. The voice's clock is
// one Web Audio clock with their clips scheduled on it by frame: a streamed line comes in pieces of about a second,
// laid end to end, which must join without a gap.
async function loadVideo(stage, caption, { persona, voice: characterVoice }) {
  const presetSel = document.getElementById('videoPreset');
  presetSel.value = pref('videoPreset', 'balanced');   // with best, Chatterbox shares too little of the GPU
  presetSel.onchange = () => { setPref('videoPreset', presetSel.value); location.reload(); };
  const canvas = Object.assign(document.createElement('canvas'), { width: 512, height: 512 });
  stage.prepend(canvas);
  const ctx = canvas.getContext('2d');
  let shown = -1;   // the frame on the canvas; the photo shows until the first one
  let seen;
  const ready = new Promise((resolve) => { seen = resolve; });   // their first frame is on the canvas
  if (persona.video_face) fetch(persona.video_face).then((r) => r.blob()).then(createImageBitmap).then((photo) => {
    if (shown < 0) ctx.drawImage(photo, 0, 0, canvas.width, canvas.height);
    photo.close();
  }).catch((err) => console.warn('[video] photo:', err.message));

  const frames = new Map();   // frame number -> ImageBitmap
  const parts = new Map();    // the reply's clips by part number, filled from its 'audio' and 'line' events
  const queued = [];          // clips decoded and not yet scheduled, in frame order
  const sources = [];         // clips scheduled on the voice's clock
  let ws = null, live = false, session = 0, P = 0, line = null;
  let active = performance.now(), lastAt = 0, last = 0;
  // While they speak, frame anchor.frame is heard at audio time anchor.time; anchor.end is the last scheduled
  // clip's end, and anchor.last says it ends the reply. held: the clock is suspended, waiting for a late frame.
  let audio = null, anchor = null, held = false;
  const clock = () => {
    audio ||= new AudioContext();
    if (audio.state === 'suspended' && !held) audio.resume().catch(() => {});
    return audio;
  };
  const heardAt = () => anchor.frame + (audio.currentTime - (audio.outputLatency || 0) - anchor.time) * VIDEO_FPS;

  function schedule() {       // the clips decoded so far onto the voice's clock, each at its own frame
    while (queued.length) {
      const clip = queued.shift();
      const at = anchor.time + (clip.frame - anchor.frame) / VIDEO_FPS, now = audio.currentTime;
      const source = audio.createBufferSource();
      source.buffer = clip.buffer;
      source.connect(audio.destination);
      source.start(Math.max(at, now), Math.max(0, now - at));     // a piece that came late starts partway in
      sources.push(source);
      anchor.end = Math.max(anchor.end, clip.frame + clip.frames);
      anchor.last ||= !!clip.last;
    }
  }
  function silence() {        // their voice stops now, whatever was scheduled
    for (const source of sources) try { source.stop(); } catch { /* not started */ }
    sources.length = 0;
    anchor = null;
    if (held) { held = false; audio.resume().catch(() => {}); }
  }

  const send = (msg) => ws?.readyState === WebSocket.OPEN && ws.send(JSON.stringify(msg));
  const wake = () => {        // someone is here: the video runs again if it was paused
    active = performance.now();
    clock();                  // a click or key lets the page start audio
    if (!live) send({ resume: true });
  };
  const forget = (below) => {
    for (const [n, bitmap] of frames) if (n < below) { bitmap.close(); frames.delete(n); }
  };
  const finish = () => {      // the reply is over, heard or cut
    if (!line) return;
    const { resolve } = line;
    line = null;
    parts.clear();
    queued.length = 0;
    resolve();
  };

  function connect() {
    const voice = encodeURIComponent(characterVoice || '');   // so the bridge can send their timbre before they speak
    ws = new WebSocket(`${location.origin.replace(/^http/, 'ws')}/api/video/live?preset=${presetSel.value}&voice=${voice}&persona=${encodeURIComponent(persona.id)}`);
    ws.binaryType = 'arraybuffer';
    ws.onmessage = (m) => (typeof m.data === 'string' ? onEvent(JSON.parse(m.data)) : onFrame(m.data));
    ws.onclose = () => {      // the bridge restarted or went away: try again
      live = false;
      silence();
      finish();
      setTimeout(connect, 3000);
    };
    if (shown < 0) caption(t('videoStarting'));
  }

  async function onFrame(buf) {
    const s = session, n = new DataView(buf).getUint32(0, true);
    const bitmap = await createImageBitmap(new Blob([new Uint8Array(buf, 4)], { type: 'image/jpeg' }));
    if (s !== session || n < Math.floor(P)) return bitmap.close();
    frames.set(n, bitmap);
  }

  function onEvent(e) {
    if (e.type === 'live') {  // a new timeline: frame numbers start again from 0
      session++;
      forget(Infinity);
      silence();
      P = 0;
      live = true;
      if (!line) caption('');
    } else if (e.type === 'stand_in') {   // their timbre for the video's voice is the stand-in's
      standIn(e.stand_in);
    } else if (e.type === 'audio' || e.type === 'line') {
      standIn(e.stand_in);
      if (e.id !== line?.id) return;   // a reply that was cut
      const clip = Object.assign(parts.get(e.part) || {}, e);
      parts.set(e.part, clip);
      if (clip.audio && clip.frame !== undefined && !clip.decoding) {
        clip.decoding = true;
        const id = line.id, bytes = Uint8Array.from(atob(clip.audio), (c) => c.charCodeAt(0));
        clock().decodeAudioData(bytes.buffer).then((buffer) => {
          if (id !== line?.id) return;
          clip.buffer = buffer;
          queued.push(clip);
          queued.sort((a, b) => a.frame - b.frame);
          if (anchor) schedule();
        }).catch((err) => console.warn('[video] clip:', err.message));
      }
    } else if (e.type === 'cut') {     // the video is silent from e.frame: skip the mouthing before it
      if (P < e.frame) P = e.frame;
      forget(Math.floor(P));
    } else if (e.type === 'end') {
      live = false;
      silence();
      finish();
    } else if (e.type === 'error') {
      if (line) line.caption(t('videoError', { e: e.error }));
      else caption(t('videoError', { e: e.error }));
      if (!e.id || e.id === line?.id) finish();
    }
  }

  function tick(now) {
    requestAnimationFrame(tick);
    const dt = Math.min(0.1, (now - (last || now)) / 1000);
    last = now;
    if (!live) return;
    if (anchor) {
      const blocked = audio.state !== 'running' && !held;    // the browser hasn't let the page play audio yet
      const p = blocked ? P + dt * VIDEO_FPS : heardAt();
      if (p >= anchor.end && !queued.length) {               // all they were given has been heard
        P = anchor.end;
        const over = anchor.last;
        silence();
        if (over) finish();
      } else {
        P = Math.max(P, p);
        if (!frames.has(Math.floor(P)) && !held) {            // the video is late: the voice waits for it
          held = true;
          audio.suspend().catch(() => {});
        } else if (frames.has(Math.floor(P)) && held) {
          held = false;
          audio.resume().catch(() => {});
        }
      }
    }
    if (!anchor) {
      let p = P + dt * VIDEO_FPS;
      const next = queued[0];
      if (next && p >= next.frame) {
        if (p - next.frame < 1) p = next.frame;               // it starts on its frame, held there until it comes
        if (frames.has(Math.floor(p))) {                     // (a clip decoded after its frame starts partway in)
          const time = clock().currentTime + 0.05 - (p - next.frame) / VIDEO_FPS;
          anchor = { frame: next.frame, time, end: next.frame, last: false };
          schedule();
          if (line && !line.heard) {
            line.heard = true;
            line.caption(line.text);
            line.onVoice?.();
          }
        }
      }
      if (frames.has(Math.floor(p))) P = p;                   // else hold the frame until the next arrives
    }
    const n = Math.floor(P);
    if (n !== shown && frames.has(n)) {
      ctx.drawImage(frames.get(n), 0, 0, canvas.width, canvas.height);
      if (shown < 0) seen();
      shown = n;
      forget(n);
    }
    if (now - lastAt > 250) {         // the model paces itself on what is shown
      send({ at: n });
      lastAt = now;
    }
  }

  // Pause when nobody is here, so the GPU can shut down: no typing or clicking for a while, or, once they have
  // picked up (their first frame shown), the tab hidden for a while. A call that rings while you look at another tab or
  // window must not stop as it goes live: it would ring on forever.
  let hiddenSince = document.hidden ? performance.now() : 0;
  for (const type of ['keydown', 'pointerdown']) document.addEventListener(type, wake, { passive: true });
  document.addEventListener('visibilitychange', () => {
    hiddenSince = document.hidden ? performance.now() : 0;
    if (!document.hidden) wake();
  });
  setInterval(() => {
    const now = performance.now();
    const away = (shown >= 0 && hiddenSince && now - hiddenSince > VIDEO_HIDDEN_MS) || now - active > VIDEO_QUIET_MS;
    if (live && !line && away) {
      live = false;
      send({ pause: true });
    }
  }, 2000);

  connect();
  requestAnimationFrame(tick);

  function speakVideo(chat, voice, signal, { caption: say, onVoice }) {
    if (signal.aborted) return Promise.resolve();
    return new Promise((resolve) => {
      line = { id: `${Date.now()}`, text: chat.reply, caption: say, onVoice, resolve, heard: false };
      active = performance.now();
      say('…');
      send({ say: { id: line.id, segments: chat.segments, pauses: chat.pauses, cues: chat.cues, voice, acting: chat.acting } });
      signal.addEventListener('abort', stop, { once: true });
    });
  }

  function stop() {            // cut them off: the voice now, the video from its next chunk
    if (!line) return;
    send({ cut: line.id });
    silence();
    finish();
  }

  // its mood sets their voice in the container (Chatterbox), and the face follows the voice
  return { ...voiceOnly, name: 'video', tier: 'cloud', acting: true, speak: speakVideo, stop, listening: wake, ready };
}

async function ttsClip(text, voice, signal) {
  const clip = await api.postClip('/api/tts', { text, voice }, signal);
  standIn(clip.standIn);
  const url = URL.createObjectURL(clip.blob);
  return { url, release: () => URL.revokeObjectURL(url) };
}
