// The page around the conversation, in WeChat's style: the icon rail; the chat list and the contacts (the personas);
// the character's profile over the chat; their pane on the right (their picture while you text, a voice call, or
// their video), floating on a phone; the chat info drawer, the emoji and + panels, light or dark, and the language. What a control does is
// main.js's, given to setupUi as handlers; showToggles and showStatus put the state back on every control showing it.
import { stored, when } from './chat.js';
import { lang, setLang, t, translate } from './i18n.js';
import * as P from './personas.js';
import { pref, setPref } from './prefs.js';

const $ = (id) => document.getElementById(id);
const $$ = (sel) => [...document.querySelectorAll(sel)];
const phone = matchMedia('(max-width: 760px)');
const darkOS = matchMedia('(prefers-color-scheme: dark)');
const EMOJI = ('😀 😁 😂 🤣 😊 😍 🥰 😘 😜 🤔 😴 😭 😤 😳 🥺 🙃 😎 🤗 🙈 😅 ' +
  '💕 ❤️ 💔 👍 👏 🙏 💪 🌹 🍜 🧋 🎮 🌙 ⭐ 🔥 🎉 ✨ ☕ 🐱 🐶 🌸').split(' ');

let toggles = {};   // as last shown: {mic, hearing, voiceOn, speakUp, interrupt, speaking}
let panel = null;   // the panel open under or over the box: 'emoji' or 'plus'
let toastTimer = 0;
let shown = null;   // the persona whose chat is open

// handlers: open(id), voiceCall(), videoCall(), hangUp(), mic(), voice(on), speakUp(on), interrupt(on), stop(),
// clear()
export function setupUi(handlers) {
  translate();
  const acts = {
    open: (b) => { handlers.open(b.dataset.id); closeList(); },
    contact: (b) => { handlers.open(b.dataset.id); showProfile(); closeList(); },
    profile: () => { drawer(false); setPanel(null); showProfile(); },
    closeProfile: () => hideProfile(),
    voiceCall: () => { hideProfile(); setPanel(null); handlers.voiceCall(); },
    videoCall: () => { hideProfile(); setPanel(null); handlers.videoCall(); },
    hangUp: () => handlers.hangUp(),
    mic: () => handlers.mic(),
    voice: () => handlers.voice(!toggles.voiceOn),
    speakUp: () => handlers.speakUp(!toggles.speakUp),
    mode: () => handlers.interrupt(!toggles.interrupt),
    stop: () => handlers.stop(),
    clear: () => {
      drawer(false);
      setPanel(null);
      $('confirmText').textContent = t('confirmClear', { name: shown ? P.short(shown) : '' });
      $('confirm').returnValue = '';   // Esc keeps the last one
      $('confirm').showModal();
    },
    stage: () => setStage(document.documentElement.classList.contains('no-stage')),
    stageSize: () => (phone.matches ? $('stagePane').classList.remove('big') : setStage(false)),
    theme: () => setTheme(dark() ? 'light' : 'dark'),
    lang: () => setLang(lang === 'zh' ? 'en' : 'zh'),
    emoji: () => setPanel('emoji'),
    plus: () => setPanel('plus'),
    drawer: () => drawer(true),
    closeDrawer: () => drawer(false),
    tab: (b) => showTab(b.dataset.tab),
  };
  document.addEventListener('click', (e) => {
    const b = e.target.closest('[data-act]');
    if (b && acts[b.dataset.act]) return acts[b.dataset.act](b);
    if (panel && !e.target.closest('#emojiPanel, #plusPanel')) setPanel(null);
    if (!e.target.closest('#list, #rail')) closeList();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    drawer(false);
    setPanel(null);
    closeList();
  });

  $('speakUp').onchange = (e) => handlers.speakUp(e.target.checked);
  $('micSwitch').onchange = (e) => { if (e.target.checked !== toggles.mic) handlers.mic(); };
  for (const b of $$('#mode button')) b.onclick = () => handlers.interrupt(b.dataset.mode === 'interrupt');
  for (const b of $$('#themeSeg button')) b.onclick = () => setTheme(b.dataset.theme);
  for (const b of $$('#langSeg button')) {
    b.classList.toggle('sel', b.dataset.lang === lang);
    b.onclick = () => setLang(b.dataset.lang);
  }
  for (const l of $$('.lang-label')) l.textContent = lang === 'zh' ? 'EN' : '中';
  $('confirm').addEventListener('close', () => {
    if ($('confirm').returnValue !== 'clear') return;
    handlers.clear();
    toast(t('cleared'));
  });

  // phone: a tap on the floating window makes it big
  $('stagePane').addEventListener('click', (e) => {
    if (phone.matches && !e.target.closest('[data-act], select')) $('stagePane').classList.add('big');
  });
  // The avatars size themselves on the window's resize: tell them when only their pane changed.
  new ResizeObserver(([entry]) => {
    if (entry.contentRect.width && entry.contentRect.height) dispatchEvent(new Event('resize'));
  }).observe($('stage'));

  $('search').oninput = (e) => {
    const q = e.target.value.trim().toLowerCase();
    for (const r of $$('.panes .row')) r.hidden = !!q && !r.textContent.toLowerCase().includes(q);
  };
  const input = $('text');
  input.addEventListener('input', typed);
  for (const emoji of EMOJI) {
    const b = Object.assign(document.createElement('button'), { type: 'button', textContent: emoji });
    b.onclick = () => {
      input.setRangeText(emoji, input.selectionStart, input.selectionEnd, 'end');
      input.focus();
      input.dispatchEvent(new Event('input'));
    };
    $('emojiPanel').append(b);
  }

  phone.addEventListener('change', () => { typed(); showChrome(); });
  darkOS.addEventListener('change', showChrome);
  setTheme(pref('theme', 'system'));
  typed();
}

// The chat list (each persona, the latest conversation first; those not yet talked to after, with their signature)
// and the contacts (the characters). current: the id of the open chat.
export function showLists(personas, current) {
  const last = (p) => stored(p.id).at(-1);
  const order = personas.map((p, i) => ({ p, i, m: last(p) }))
    .sort((a, b) => (b.m?.at || 0) - (a.m?.at || 0) || a.i - b.i);
  $('chatRows').replaceChildren(...order.map(({ p, m }) => row(p, 'open', current,
    m ? (m.role === 'user' && m.spoken ? t('voicePrefix') : '') + m.content : P.profile(p).status || t('sayHi'),
    m ? when(m.at, true) : '')));
  const sub = (p) => [P.profile(p).work, P.profile(p).region].filter(Boolean).join(' · ');
  $('characterRows').replaceChildren(...personas.map((p) => row(p, 'contact', current, sub(p))));
  const q = $('search').value.trim().toLowerCase();
  if (q) for (const r of $$('.panes .row')) r.hidden = !r.textContent.toLowerCase().includes(q);
}

function row(p, act, current, subText, time = '') {
  const r = Object.assign(document.createElement('button'), { className: 'row' + (p.id === current ? ' active' : '') });
  Object.assign(r.dataset, { act, id: p.id });
  const main = el('span', 'row-main');
  const top = el('span', 'row-top');
  top.append(el('span', 'row-name', P.name(p)), el('span', 'row-time', time));
  main.append(top, el('span', 'row-sub', subText));
  r.append(P.face(p), main);
  return r;
}

// The character, wherever the page shows who the chat is with: the header, their pane, the drawer, the profile.
export function showPersona(p) {
  shown = p;
  const prof = P.profile(p);
  document.title = `${P.name(p)} · open-interactive-avatar`;
  $('headFace').replaceChildren(P.face(p));
  $('headName').textContent = P.name(p);
  $('cardName').textContent = P.name(p);
  $('cardStatus').textContent = prof.status || '';
  $('cardPhoto').replaceChildren(photo(p));
  $('cardPhoto').style.background = p.color;
  $('phFace').replaceChildren(P.face(p));
  $('phName').textContent = P.name(p);
  $('phBg').style.backgroundImage = p.photo ? `url("${p.photo}")` : 'none';
  $('phBg').style.backgroundColor = p.color;
  $('whoFace').replaceChildren(P.face(p));
  $('whoName').textContent = P.name(p);
  $('whoSub').textContent = P.otherName(p);
  $('videoGroup').hidden = false;
  $('profileFace').replaceChildren(P.face(p));
  $('profileName').textContent = P.name(p);
  $('profileOther').textContent = P.otherName(p);
  $('profileStatus').textContent = prof.status || '';
  $('profileAge').textContent = prof.age || '—';
  $('profileRegion').textContent = prof.region || '—';
  $('profileWork').textContent = prof.work || '—';
  $('profileIntro').textContent = prof.intro || '';
  // their album: the one that is their photo is marked, and tapping another makes it theirs (main.js, 'pick-photo')
  const photos = (p.photos || []).map((src) => {
    const img = Object.assign(document.createElement('img'), { src, alt: '', loading: 'lazy', title: t('setPhoto') });
    img.classList.toggle('current', src === p.photo);
    img.onclick = () => window.dispatchEvent(new CustomEvent('pick-photo', { detail: src }));
    return img;
  });
  $('profilePhotos').replaceChildren(...(photos.length ? photos : [el('span', 'empty', t('noPhotos'))]));
}

// their photo filling their pane, or their initial
function photo(p) {
  if (!p.photo) return el('span', 'initial', [...P.short(p)][0] || '?');
  const img = Object.assign(document.createElement('img'), { src: p.photo, alt: '' });
  img.onerror = () => img.replaceWith(el('span', 'initial', [...P.short(p)][0] || '?'));
  return img;
}

export function showProfile() {
  $('profile').hidden = false;
  $('chat').classList.add('profile-open');
}

export function hideProfile() {
  $('profile').hidden = true;
  $('chat').classList.remove('profile-open');
}

// the character's pane: 'text' (their picture), 'voice' (a voice call) or 'video' (their avatar); a call opens it
export function showMode(mode) {
  const stage = $('stage');
  for (const m of ['text', 'voice', 'video']) stage.classList.toggle(`mode-${m}`, m === mode);
  if (mode !== 'text') {
    document.documentElement.classList.remove('no-stage');
    if (phone.matches) $('stagePane').classList.add('big');
    showChrome();
  }
  $('ph').hidden = mode === 'text';
}

// the toggles, on every control that shows them: {mic, hearing, voiceOn, speakUp, interrupt, speaking}
export function showToggles(s) {
  toggles = s;
  for (const b of $$('[data-act="mic"]')) b.classList.toggle('on', s.mic);
  for (const b of $$('[data-act="voice"]')) b.classList.toggle('on', s.voiceOn);
  for (const b of $$('[data-act="speakUp"]')) b.classList.toggle('on', s.speakUp);
  for (const b of $$('[data-act="stop"]')) b.disabled = !s.speaking;
  for (const u of $$('.voice-icon')) u.setAttribute('href', s.voiceOn ? '#i-vol' : '#i-vol-off');
  for (const u of $$('.mode-icon')) u.setAttribute('href', s.interrupt ? '#i-zap' : '#i-queue');
  for (const l of $$('.mode-label')) l.textContent = t(s.interrupt ? 'interrupt' : 'queue');
  for (const l of $$('.voice-label')) l.textContent = t(s.voiceOn ? 'speakerOn' : 'muted');
  for (const l of $$('.mic-label')) l.textContent = t(s.mic ? 'micOn' : 'micOff');
  for (const l of $$('.listen-text')) l.textContent = t(s.hearing ? 'hearing' : 'listenText');
  $('mic').title = t(s.mic ? 'micStop' : 'mic');
  $$('.mmic-icon')[0].setAttribute('href', s.mic ? '#i-keyboard' : '#i-mic');   // phone: back to typing
  $('composer').classList.toggle('listening', s.mic);
  $('composer').classList.toggle('hearing', s.hearing);

  $('micSwitch').checked = s.mic;
  $('speakUp').checked = s.speakUp;
  for (const b of $$('#mode button')) b.classList.toggle('sel', (b.dataset.mode === 'interrupt') === s.interrupt);
  $('modeSub').textContent = t(s.interrupt ? 'modeInterrupt' : 'modeQueue');
}

// what the character is doing, in the header and on their pane. kind: speaking, thinking, hearing, listening, offline, or ''
export function showStatus(kind, text) {
  for (const chip of [$('status'), $('stageChip')]) {
    chip.textContent = text;
    chip.dataset.s = kind;
  }
  for (const k of ['speaking', 'thinking', 'hearing']) $('stage').classList.toggle(k, kind === k);
}

// the line under their name on the call screen (the call's time, or what their video is doing); null hides the screen
export function showStageLabel(text) {
  $('ph').hidden = text === null;
  if (text !== null) $('phLabel').textContent = text;
}

export function toast(text) {
  const el = $('toast');
  el.textContent = text;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2200);
}

// the box was typed in or emptied: Send is there only with something to send, and on a phone the box grows
export function typed() {
  const input = $('text');
  $('send').disabled = !input.value.trim();
  input.style.height = '';
  if (phone.matches) {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 120) + 'px';
  }
}

function el(tag, className, text) {
  const e = document.createElement(tag);
  e.className = className;
  if (text) e.textContent = text;
  return e;
}

function dark() {
  const theme = pref('theme', 'system');
  return theme === 'dark' || (theme === 'system' && darkOS.matches);
}

function setTheme(theme) {
  setPref('theme', theme);
  if (theme === 'system') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  showChrome();
}

function setStage(open) {
  setPref('avatarPane', open ? 'open' : 'closed');
  document.documentElement.classList.toggle('no-stage', !open);
  showChrome();
}

function setPanel(name) {
  panel = panel === name ? null : name;
  $('emojiPanel').hidden = panel !== 'emoji';
  $('chat').classList.toggle('plus', panel === 'plus');
}

function drawer(open) {
  $('drawer').classList.toggle('open', open);
  $('drawer').inert = !open;
  $('scrim').classList.toggle('show', open);
  if (open) setPanel(null);
}

function closeList() {
  $('app').classList.remove('list-open');
}

// The rail's tabs. In a narrower window the list isn't shown beside the chat: the rail opens it over the chat, and
// picking a chat closes it again.
function showTab(tab) {
  for (const b of $$('.rail-btn[data-tab]')) b.classList.toggle('active', b.dataset.tab === tab);
  for (const p of $$('[data-pane]')) p.hidden = p.dataset.pane !== tab;
  $('app').classList.add('list-open');
}

// the controls that show the theme and the pane's size
function showChrome() {
  for (const u of $$('.theme-icon')) u.setAttribute('href', dark() ? '#i-sun' : '#i-moon');
  for (const b of $$('#themeSeg button')) b.classList.toggle('sel', b.dataset.theme === pref('theme', 'system'));
  for (const b of $$('[data-act="stage"]')) b.classList.toggle('on', !document.documentElement.classList.contains('no-stage'));
  for (const u of $$('.size-icon')) u.setAttribute('href', phone.matches ? '#i-shrink' : '#i-x');
}
