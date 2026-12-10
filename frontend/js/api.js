// Requests to the bridge, which also serves this page.

async function request(path, body, signal) {
  const init = body === undefined ? { signal } : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
  };
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try { detail = (await res.json()).detail || detail; } catch (e) { /* not JSON */ }
    throw new Error(detail);
  }
  return res;
}

export const get = async (path) => (await request(path)).json();
export const post = async (path, body, signal) => (await request(path, body, signal)).json();
export const postBlob = async (path, body, signal) => (await request(path, body, signal)).blob();
// a voice clip, and why it is in the character's stand-in voice ('' when it isn't; see standIn in avatars.js)
export async function postClip(path, body, signal) {
  const res = await request(path, body, signal);
  return { blob: await res.blob(), standIn: decodeURIComponent(res.headers.get('X-Stand-In') || '') };
}
