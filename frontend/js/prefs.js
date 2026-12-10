// Settings that outlive a reload, in localStorage (which some private windows don't offer).

export function pref(key, fallback) {
  try { return localStorage.getItem(key) || fallback; } catch (e) { return fallback; }
}

export function setPref(key, value) {
  try { localStorage.setItem(key, value); } catch (e) { /* not kept */ }
}
