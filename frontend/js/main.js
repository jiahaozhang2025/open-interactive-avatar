// open-interactive-avatar: chats with characters, the personas (personas.js), each in their own role and with their
// own history. A chat is text; a voice call adds the character's voice (and the hands-free mic); a video call shows
// their avatar (avatars.js) and speaks through it. Each message goes to the bridge's /api/chat with the conversation
// so far, the character's id and the page's language. The page around it is ui.js's; its controls do what they do here:
//   mic         hands-free listening (mic.js): just talk, and what you say is sent when you stop
//   Interrupt   a new message cuts off the reply in progress, whether it is still being written or said, and so
//               does starting to talk over them
//   Queue       messages are answered in order, and the replies are said one after another
//   speak up    the character speaks up on their own when you've been quiet: after about 25 s, then once more
//               after about a minute, and not again until you say something (/api/speak_up; the model may also let it be)
//   Stop        cuts off what they are saying
// A video call reloads the page with the avatar (localStorage 'videoCall'), and hanging up reloads it without, so
// nothing of the avatar (the GPU it uses, the video's Modal container) outlives the call. While a call rings, what
// the mic hears is not sent: the character hasn't picked up yet.
import * as api from './api.js';
import { initAvatar, voiceOnly } from './avatars.js';
import { Conversation } from './chat.js';
import { lang, t } from './i18n.js';
import { setupMic } from './mic.js';
import * as P from './personas.js';
import { pref, setPref } from './prefs.js';
import * as ui from './ui.js';

const HISTORY = 12;   // earlier messages sent with each new one (the bridge has a limit of its own)
const SPEAK_UP_AFTER_S = [25, 60];   // quiet this long after their last line, the character says something on their own
const RING_MIN_S = 3;                // a call rings at least this long, even when the character is ready at once

const $ = (id) => document.getElementById(id);
const input = $('text');
// the words being said
const caption = (text) => { $('caption').textContent = text; };
// A reply's *narrations* (what the character does, not what they say) aren't said: they show on a line of their own
// at the bottom of a call, from when they start the reply until there has been time to read them.
const NARRATION = /\*([^*]+)\*/g;
const unnarrated = (text) => text.replace(NARRATION, ' ').replace(/\s{2,}/g, ' ').trim();
const readMs = (text) => 1500 + 60 * (text.length + 2 * (text.match(/\p{Script=Han}/gu) || []).length);
let narrationShown = 0;
let narrationTimer = 0;
function narrate(reply) {
  clearTimeout(narrationTimer);
  $('narration').textContent = [...reply.matchAll(NARRATION)].map((m) => m[1].trim()).join('  ');
  narrationShown = performance.now();
}
// the reply is over: the narration stays a little longer, as long as it takes to read in all
function narrated() {
  const text = $('narration').textContent;
  if (!text) return;
  const left = Math.max(1500, readMs(text) - (performance.now() - narrationShown));
  narrationTimer = setTimeout(() => { $('narration').textContent = ''; }, left);
}

let personas = [];
let persona = null;                 // whose chat is open
let convo = null;
let call = null;                    // null (a text chat), 'voice' or 'video'
let callStart = 0;                  // when the character answered; 0 while the call is still ringing
let ring = 0;                       // the ringing call, so an old one can't answer a new one
let rang = 0;                       // when it started ringing
let callTimer = 0;
let avatar = voiceOnly;
let avatarReady = Promise.resolve(voiceOnly);

let interrupt = true;
let voiceOn = false;                // the character's voice: on in a call (the speaker button mutes it), off in a text chat
const chats = new Set();            // the chat requests in flight, as AbortControllers
let writing = 0;                    // of those, the replies to your messages (the typing dots)
const replies = [];                 // replies waiting to be said
let speech = null;                  // the reply being said, as an AbortController
let speaking = false;
let answered = Promise.resolve();   // queue mode: the answer the next message waits for
let micOn = false;
let listening = false;              // you are talking (from when the mic hears you start until it has the words)
let lastReply = '';                 // what the character said last, to tell their voice from yours
let speakUp = pref('speakUp', 'on') === 'on';
let spokeUp = 0;                    // lines the character has said on their own since your last message
let quietSince = performance.now(); // your last message, or the last key you typed
let speakUpTimer = 0;
let offline = false;

// spoken: it came from the mic, and what is in the box stays there
function send(text, spoken = false) {
  text = text.trim();
  if (!text || !persona) return;
  if (!spoken) {
    input.value = '';
    ui.typed();
  }
  quietSince = performance.now();
  spokeUp = 0;
  clearTimeout(speakUpTimer);
  if (interrupt) stopAll();
  const turn = { message: convo.add('user', text, spoken ? { spoken } : {}), sent: performance.now(), ctl: new AbortController() };
  chats.add(turn.ctl);
  answered = answer(turn, interrupt ? null : answered);
}

async function answer(turn, previous) {
  let typing = false;
  try {
    await previous;   // queue mode: after the answer before, so that it is in the history
    await avatarReady;
    if (turn.ctl.signal.aborted) return;
    avatar.thinking();
    typing = true;
    writing++;
    convo.writing(true);
    refresh();
    const chat = await api.post('/api/chat', {
      text: turn.message.content, history: convo.before(turn.message, HISTORY), acting: avatar.acting,
      moods: avatar.moods, tier: avatar.tier, persona: persona.id, language: lang,
    }, turn.ctl.signal);
    turn.replied = performance.now();
    say(chat, turn, convo.add('assistant', chat.reply, chat.acting ? { acting: chat.acting } : {}));
  } catch (err) {
    if (turn.ctl.signal.aborted) return;
    convo.note(t('noReply', { e: err.message }));
    if (!speaking) avatar?.idle();
  } finally {
    chats.delete(turn.ctl);
    if (typing) {
      writing--;
      convo.writing(writing > 0);
      refresh();
    }
  }
}

// turn: the message it answers, for the latency log (none when the character speaks up on their own). message:
// theirs, on screen
function say(chat, turn, message) {
  lastReply = unnarrated(chat.reply);
  if (!voiceOn) {
    if (call) {
      caption(lastReply);
      narrate(chat.reply);
      narrated();
    }
    avatar.idle();
    waitToSpeakUp();
    return;
  }
  replies.push({ chat, turn, message });
  if (!speaking) sayAll();
}

async function sayAll() {
  speaking = true;
  mic.characterSpeaking(true);
  refresh();
  while (replies.length) {
    const { chat, turn, message } = replies.shift();
    speech = new AbortController();
    convo.saying(message);
    narrate(chat.reply);
    const words = unnarrated(chat.reply);   // the bridge's segments are spoken words already
    if (words) {
      await avatar.speak({ ...chat, reply: words }, P.voice(persona), speech.signal,
        { caption, onVoice: turn && (() => logLatency(turn)) });
    }
    narrated();
  }
  convo.saying(null);
  speech = null;
  speaking = false;
  mic.characterSpeaking(false);
  refresh();
  if (!chats.size) {
    avatar.idle();
    waitToSpeakUp();
  }
}

function waitToSpeakUp() {
  clearTimeout(speakUpTimer);
  if (!speakUp || spokeUp >= SPEAK_UP_AFTER_S.length) return;
  speakUpTimer = setTimeout(speakUpNow, SPEAK_UP_AFTER_S[spokeUp] * (0.8 + 0.4 * Math.random()) * 1000);
}

async function speakUpNow() {
  // not while a reply is on its way or being said, while you type or talk, or with nobody looking
  if (speaking || chats.size || listening || input.value.trim() || document.hidden || !convo?.messages.length) {
    return waitToSpeakUp();
  }
  const ctl = new AbortController();
  chats.add(ctl);
  try {
    const chat = await api.post('/api/speak_up', {
      history: convo.before(null, HISTORY), quiet_s: (performance.now() - quietSince) / 1000, acting: avatar.acting,
      moods: avatar.moods, tier: avatar.tier, persona: persona.id, language: lang,
    }, ctl.signal);
    if (ctl.signal.aborted) return;
    spokeUp++;                      // whether they said something or let it be, the next try waits longer
    if (!chat.reply) return waitToSpeakUp();
    say(chat, null, convo.add('assistant', chat.reply, chat.acting ? { acting: chat.acting } : {}));
  } catch (err) {
    if (!ctl.signal.aborted) console.warn('[speak up]', err.message);
  } finally {
    chats.delete(ctl);
  }
}

// stop speaking, and drop the replies waiting to be said
function stopAudio() {
  replies.length = 0;
  speech?.abort();
  avatar?.stop();
}

// also drop the replies still being written
function stopAll() {
  for (const ctl of chats) ctl.abort();
  stopAudio();
}

function logLatency(turn) {
  const s = (x) => ((x - turn.sent) / 1000).toFixed(2);
  console.info(`[latency] Send → reply ${s(turn.replied)} s → first voice ${s(performance.now())} s (${avatar.name})`);
}

// a chat with someone else: the call (if any) ends, and their conversation takes the log's place
function open(id) {
  const p = personas.find((x) => x.id === id);
  if (!p || p === persona) return;
  P.open(p);
  if (call === 'video') {           // the video goes with the reload
    setPref('videoCall', '');
    location.reload();
    return;
  }
  if (call === 'voice') hangUp();
  stopAll();
  persona = p;
  showPersona();
}

function showPersona() {
  ui.showPersona(persona);
  convo = new Conversation($('log'), persona.id, () => P.face(persona), () => ui.showLists(personas, persona.id));
  ui.showLists(personas, persona.id);
  if (restartBridge.length) convo.note(t('restartBridge', { f: restartBridge.join(', ') }));
  if (persona.problems?.length) convo.note(t('missingFiles', { f: persona.problems.join(', ') }));
  spokeUp = 0;
  clearTimeout(speakUpTimer);
  lastReply = '';
  caption('');
  narrate('');
  refresh();
  api.post('/api/warmup', { acting: avatar.acting, tier: avatar.tier, persona: persona.id, language: lang })
    .catch((err) => console.warn('[warmup]', err.message));
}

function voiceCall() {
  if (!persona || call) return;
  call = 'voice';
  voiceOn = true;
  ringing();
  ui.showMode('voice');
  if (!micOn) {
    setPref('micForCall', 'on');    // the call turned the mic on: hanging up turns it off
    mic.toggle();
  }
  refresh();
  // it rings until all the character needs to answer is ready: their chat model, their voice (a voice that runs on
  // Modal starts now, up to two minutes cold) and the speech recognizer
  const mine = ring;
  api.post('/api/warmup', { tier: avatar.tier, persona: persona.id, language: lang, call: 'voice' })
    .catch((err) => console.warn('[warmup]', err.message))
    .then(rung)
    .then(() => { if (ring === mine && call === 'voice') pickUp(); });
}

// it has rung for at least RING_MIN_S
const rung = () => new Promise((done) => setTimeout(done, RING_MIN_S * 1000 - (performance.now() - rang)));

function videoCall() {
  if (!persona || call === 'video') return;
  if (call === 'voice') hangUp();
  setPref('videoCall', persona.id);
  if (!micOn) {
    setPref('micForCall', 'on');
    setPref('listen', 'on');        // the mic starts with the page
  }
  location.reload();
}

function hangUp() {
  const micForCall = pref('micForCall', '') === 'on';
  setPref('micForCall', '');
  if (call === 'video') {
    setPref('videoCall', '');
    if (micForCall) setPref('listen', 'off');
    location.reload();
    return;
  }
  if (call !== 'voice') return;
  stopAudio();
  convo.note(callStart ? t('callEnded', { t: clock() }) : t('callCancelled'));
  clearInterval(callTimer);
  ring++;
  call = null;
  voiceOn = false;
  if (micForCall && micOn) mic.toggle();
  ui.showMode('text');
  caption('');
  narrate('');
  refresh();
}

function ringing() {
  ring++;
  rang = performance.now();
  callStart = 0;
  clearInterval(callTimer);
  ui.showStageLabel(t('calling'));
}

// the character picks up: the call's clock starts
function pickUp() {
  startClock();
  if (call === 'voice') ui.showStageLabel(t('voiceCallAt', { t: clock() }));
  refresh();
}

function startClock() {
  callStart = Date.now();
  clearInterval(callTimer);
  callTimer = setInterval(() => {
    if (call === 'voice') ui.showStageLabel(t('voiceCallAt', { t: clock() }));
    refresh();
  }, 1000);
}

function clock() {
  const s = Math.floor((Date.now() - callStart) / 1000);
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}

// what the character is doing and how the toggles stand, everywhere the page shows them
function refresh() {
  ui.showToggles({ mic: micOn, hearing: listening, voiceOn, speakUp, interrupt, speaking });
  if (offline) ui.showStatus('offline', t('offline'));
  else if (speaking) ui.showStatus('speaking', t('speaking'));
  else if (writing) ui.showStatus('thinking', t('typing'));
  else if (listening) ui.showStatus('hearing', t('hearing'));
  else if (call && !callStart) ui.showStatus('', t('calling'));
  else if (call) ui.showStatus(micOn ? 'listening' : '', t(call === 'voice' ? 'voiceCallAt' : 'videoCallAt', { t: clock() }));
  else ui.showStatus(micOn ? 'listening' : '', micOn ? t('listening') : persona ? P.profile(persona).region || '' : t('connecting'));
}

ui.setupUi({
  open,
  voiceCall,
  videoCall,
  hangUp,
  mic: () => mic.toggle(),
  voice: (on) => {
    voiceOn = on;
    if (!voiceOn) stopAudio();
    refresh();
  },
  speakUp: (on) => {
    speakUp = on;
    setPref('speakUp', speakUp ? 'on' : 'off');
    if (speakUp) waitToSpeakUp();
    else clearTimeout(speakUpTimer);
    refresh();
  },
  interrupt: (on) => {
    interrupt = on;
    refresh();
  },
  stop: () => stopAudio(),
  clear: () => {
    stopAll();
    convo?.clear();
    // the voice clips the bridge cached of the character's lines go too
    if (persona) api.post('/api/forget', { persona: persona.id }).catch((err) => console.warn('[forget]', err.message));
    caption('');
    narrate('');
    clearTimeout(speakUpTimer);
  },
});

$('send').onclick = () => send(input.value);
input.onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    send(input.value);
  }
};
input.addEventListener('input', () => {   // typing: the character waits for you
  quietSince = performance.now();
  if (!speaking && !chats.size) waitToSpeakUp();
});
const presetSel = $('videoPreset');       // the video persona's call quality (avatars.js reloads the call on a change)
presetSel.value = pref('videoPreset', 'balanced');
presetSel.addEventListener('change', () => setPref('videoPreset', presetSel.value));

const mic = setupMic({
  language: lang,
  onState: (on) => {
    micOn = on;
    refresh();
  },
  onSpeech: () => {
    if (ringingNow()) return;       // still ringing: you, before the character is there
    listening = true;
    quietSince = performance.now();
    clearTimeout(speakUpTimer);
    avatar?.listening();
    if (interrupt && speaking) stopAudio();   // you talked over them
    refresh();
  },
  onText: (text) => {
    listening = false;
    if (ringingNow()) return refresh();
    if (!echo(text)) send(text, true);
    else if (!speaking && !chats.size) avatar?.idle();
    refresh();
  },
  onNoise: () => {
    listening = false;
    if (!speaking && !chats.size) avatar?.idle();
    refresh();
  },
  onError: (error) => convo?.note(t('micUnavailable', { e: error })),
});

const ringingNow = () => call && !callStart;

// The character's own voice, heard back through the speakers: nearly all its words are in what they just said.
function echo(text) {
  const words = (s) => s.toLowerCase().match(/\p{Script=Han}|[\p{L}\p{N}']+/gu) || [];
  const heard = words(text), theirs = new Set(words(lastReply));
  return heard.length >= 3 && heard.filter((w) => theirs.has(w)).length / heard.length > 0.8;
}

// Said once a page: things that would otherwise only show as the character sounding or looking wrong.
let restartBridge = [];             // the bridge's code or settings changed since it started (/api/health)
const standInSaid = new Set();
window.addEventListener('stand-in', ({ detail: why }) => {
  const key = why.startsWith('missing ') ? 'missing' : why;
  if (standInSaid.has(key)) return;
  standInSaid.add(key);
  const text = why === 'starting' ? t('standInStarting')
    : why.startsWith('missing ') ? t('standInMissing', { f: why.slice(8) }) : t('standInFailed', { e: why });
  console.warn('[voice] stand-in:', why);
  convo?.note(text);
  if (call) ui.toast(text);
});

// a photo tapped in the character's album becomes their photo, and their next video call's face
window.addEventListener('pick-photo', async ({ detail: src }) => {
  if (!persona || src === persona.photo || !confirm(t('setPhotoAsk'))) return;
  try {
    const fresh = await api.post('/api/photo', { persona: persona.id, photo: src });
    personas = personas.map((p) => (p.id === fresh.id ? fresh : p));
    persona = fresh;
    ui.showPersona(persona);
    ui.showLists(personas, persona.id);
    ui.toast(t('photoSet'));
  } catch (err) {
    ui.toast(t('photoNotSet', { e: err.message }));
  }
});

async function start() {
  refresh();
  const health = api.get('/api/health').then((h) => { restartBridge = h.restart || []; }).catch(() => {});
  try {
    personas = await P.loadPersonas();
    await health;
  } catch (err) {
    await health;                   // up but failing: an old bridge on new files, most likely
    offline = true;
    refresh();
    const why = restartBridge.length ? t('restartBridge', { f: restartBridge.join(', ') }) : t('bridgeOffline');
    caption(why);
    $('log').replaceChildren(Object.assign(document.createElement('div'), { className: 'note', textContent: why }));
    return;
  }
  persona = personas.find((p) => p.id === P.currentId(personas));
  if (!persona) return;
  const calling = pref('videoCall', '');
  if (calling && calling !== persona.id) setPref('videoCall', '');
  if (calling !== persona.id) {
    showPersona();
    ui.showMode('text');
    return;
  }
  // the character's video call: the avatar loads while their chat shows, and it rings until they can be seen and heard
  call = 'video';
  voiceOn = true;
  ringing();
  ui.showMode('video');
  avatarReady = initAvatar($('stage'), caption, persona, persona.voices?.en).then((a) => (avatar = a));
  showPersona();
  const a = await avatarReady;
  refresh();
  const warm = a === voiceOnly ? null       // the character's chat model and voice for this call (the video's runs on its GPU)
    : api.post('/api/warmup', { acting: a.acting, tier: a.tier, persona: persona.id, language: lang, call: 'video' })
      .catch((err) => console.warn('[warmup]', err.message));
  await Promise.all([a.ready, warm, rung()]);   // the video avatar: its first frame
  ui.showStageLabel(a === voiceOnly ? t('avatarFailed') : null);
  pickUp();
}

start();
