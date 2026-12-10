// The characters, each a contact (the bridge's /api/personas, from personas.json):
// their names and profile in both languages, their voices, and the avatar their video call shows. Each has their own
// chat.
import * as api from './api.js';
import { lang, pick } from './i18n.js';
import { pref, setPref } from './prefs.js';

export async function loadPersonas() {
  return (await api.get('/api/personas')).personas;
}

// the one whose chat is open: the last one opened, or the first
export function currentId(personas) {
  const id = pref('persona', '');
  return personas.some((p) => p.id === id) ? id : personas[0]?.id;
}

export function open(p) {
  setPref('persona', p.id);
}

export const name = (p) => pick(p.name);
export const short = (p) => pick(p.short) || name(p);
export const profile = (p) => pick(p.profile) || {};
export const voice = (p) => p.voices?.[lang] || p.voices?.en || 'default';
// the other language's name, under theirs in their profile
export const otherName = (p) => p.name?.[lang === 'zh' ? 'en' : 'zh'] || '';

// their face: their photo, or their initial on their colour until they have one (or if it doesn't load)
export function face(p, className = 'avatar') {
  const el = document.createElement('span');
  el.className = className;
  el.style.background = p.color;
  const initial = () => { el.textContent = [...short(p)][0] || '?'; };
  if (p.photo) {
    const img = Object.assign(document.createElement('img'), { src: p.photo, alt: '' });
    img.onerror = () => { img.remove(); initial(); };
    el.append(img);
  } else {
    initial();
  }
  return el;
}
