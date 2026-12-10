// A conversation with one persona: the messages on screen, as WeChat's bubbles, and the history sent with each new
// message. Each persona's is kept in localStorage under its own key, so it survives a reload (as a video call does)
// and switching to another chat and back.
import { lang, locale, t } from './i18n.js';
import { pref, setPref } from './prefs.js';

const KEEP = 100;
const GAP_MS = 5 * 60_000;   // after a pause this long, the time shows above the next message

const keyOf = (id) => `conversation:${id}`;

// a persona's messages, for the chat list's preview
export function stored(id) {
  try { return JSON.parse(pref(keyOf(id), '[]')); } catch (e) { return []; }
}

export class Conversation {
  #rows = new Map();   // message → its row on screen
  #typing;

  // characterFace(): a new element of the character's face, for each of their messages. changed(): after a message
  // is added or cleared
  constructor(log, id, characterFace, changed = () => {}) {
    this.log = log;
    this.key = keyOf(id);
    this.characterFace = characterFace;
    this.changed = changed;
    this.#typing = this.#row(false, bubble(dot(), dot(), dot()), 'typing');
    log.replaceChildren();
    this.messages = stored(id);
    this.messages.forEach((m, i) => this.#show(m, this.messages[i - 1], false));
  }

  // extra: {spoken: true} for what you said to the mic; {acting} for how the character said theirs ("playful | twirls around once")
  add(role, content, extra = {}) {
    const m = { role, content, at: Date.now(), ...extra };
    this.messages.push(m);
    this.messages.splice(0, this.messages.length - KEEP);
    setPref(this.key, JSON.stringify(this.messages));
    this.#show(m, this.messages[this.messages.length - 2], true);
    this.changed();
    return m;
  }

  // up to n messages before m, as the chat model takes them (the character's with their acting: the bridge shows it to the
  // model, which otherwise soon stops writing any)
  before(m, n) {
    const i = this.messages.indexOf(m);
    const end = i < 0 ? this.messages.length : i;
    return this.messages.slice(Math.max(0, end - n), end)
      .map(({ role, content, acting }) => (acting ? { role, content, acting } : { role, content }));
  }

  // a line from the app rather than either of them, not kept
  note(text) {
    this.#insert(el('div', 'note', text), true);
  }

  // the character is writing a reply: three dots in a bubble of theirs, under the last message
  writing(on) {
    if (!on) this.#typing.remove();
    else if (!this.#typing.isConnected) this.#insert(this.#typing, true);
  }

  // the message they are saying (a wave beside it), or null
  saying(m) {
    for (const r of this.log.querySelectorAll('.msg.speaking')) r.classList.remove('speaking');
    if (m) this.#rows.get(m)?.classList.add('speaking');
  }

  clear() {
    this.messages = [];
    setPref(this.key, '[]');
    this.#rows.clear();
    this.log.replaceChildren();
    this.changed();
  }

  #show(m, before, fresh) {
    if (!before || m.at - before.at > GAP_MS) this.#insert(el('div', 'time-sep', when(m.at)));
    const b = bubble(...said(m.content));
    if (m.spoken) b.prepend(icon('i-mic', 'via'));
    const r = this.#row(m.role === 'user', b, fresh ? 'new' : '');
    this.#rows.set(m, r);
    this.#insert(r, fresh);
  }

  // a message's row: the face, the bubble, and on their side the wave that shows while they say it
  #row(mine, b, extra) {
    const r = el('div', `msg ${mine ? 'me' : 'ai'} ${extra}`.trim());
    let face;
    if (mine) {
      face = el('span', 'avatar me');
      face.append(icon('i-user'));
    } else {
      face = this.characterFace();
    }
    r.append(face, b);
    if (!mine) {
      // drawn here rather than from the sprite, so that CSS can animate the arcs
      const wave = el('span', 'wave');
      wave.innerHTML = '<svg class="ic" viewBox="0 0 16 24"><circle cx="4" cy="12" r="1.4" fill="currentColor" stroke="none"/>'
        + '<path class="a2" d="M8.95 7.05a7 7 0 0 1 0 9.9"/><path class="a3" d="M11.78 4.22a11 11 0 0 1 0 15.56"/></svg>';
      r.append(wave);
    }
    return r;
  }

  // above the typing dots, if they show
  #insert(node, smooth = false) {
    this.log.insertBefore(node, this.#typing.isConnected ? this.#typing : null);
    requestAnimationFrame(() => this.log.scrollTo({ top: this.log.scrollHeight, behavior: smooth ? 'smooth' : 'auto' }));
  }
}

// WeChat's times: 13:42, Yesterday 22:14, Monday 09:05, then the date. short: the chat list's, without the time
export function when(at, short = false) {
  const d = new Date(at);
  const time = d.toLocaleTimeString(locale, { hour: '2-digit', minute: '2-digit', hour12: false });
  const days = Math.round((new Date().setHours(0, 0, 0, 0) - new Date(at).setHours(0, 0, 0, 0)) / 864e5);
  const sep = lang === 'zh' ? '' : ' ';
  if (days === 0) return time;
  if (days === 1) return short ? t('yesterday') : t('yesterday') + sep + time;
  if (days < 7) return d.toLocaleDateString(locale, { weekday: short ? 'short' : 'long' }) + (short ? '' : ' ' + time);
  return d.toLocaleDateString(locale) + (short ? '' : ' ' + time);
}

function el(tag, className, text) {
  const e = document.createElement(tag);
  e.className = className;
  if (text) e.textContent = text;
  return e;
}

// a message's words as text, and each *narration* in it (an action or a description, which the narrator reads) set apart
function said(text) {
  return text.split(/(\*[^*]+\*)/).filter(Boolean)
    .map((part) => (/^\*[^*]+\*$/.test(part) ? el('em', 'narration', part.slice(1, -1)) : document.createTextNode(part)));
}

function bubble(...content) {
  const b = el('div', 'bubble');
  b.append(...content);
  return b;
}

function dot() {
  return document.createElement('i');
}

function icon(id, className = '') {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('class', `ic ${className}`.trim());
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  use.setAttribute('href', '#' + id);
  svg.append(use);
  return svg;
}
