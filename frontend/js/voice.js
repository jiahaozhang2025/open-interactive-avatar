// Speaking a reply as clips from the bridge, for the avatars without a voice server of their own.
// Every segment is asked for at once (the bridge makes them in that order), and each plays as soon as
// it and the ones before it are ready, after its pause (pauses[i], in seconds: for an action between their words).
//
//   hooks.synth(text, signal)  -> {url, anim?, release?}
//   hooks.start(audio, clip)   a clip starts (lip sync)
//   hooks.end(audio)           a clip ends or is cut off
//   hooks.caption(text)        the words being said
//   hooks.onVoice()            the first clip is audible
export async function playClips(segments, hooks, signal, pauses = []) {
  const clips = segments.map((text) => hooks.synth(text, signal).catch((err) => {
    if (!signal.aborted) console.warn('[voice]', err.message);
    return null;
  }));
  try {
    for (let i = 0; i < segments.length && !signal.aborted; i++) {
      // the pause runs from the end of the clip before, while this one may still be coming
      const [clip] = await Promise.all([clips[i], i > 0 && pauses[i] > 0 ? wait(pauses[i] * 1000, signal) : null]);
      if (!clip || signal.aborted) continue;
      hooks.caption(segments[i]);
      await play(clip, hooks, signal, i === 0);
    }
  } finally {
    for (const c of clips) c.then((clip) => clip?.release?.());
  }
}

// ms, or until the signal aborts
function wait(ms, signal) {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener('abort', () => { clearTimeout(timer); resolve(); }, { once: true });
  });
}

function play(clip, hooks, signal, first) {
  return new Promise((resolve) => {
    const audio = new Audio(clip.url);
    let over = false;
    const done = () => {
      if (over) return;
      over = true;
      signal.removeEventListener('abort', cut);
      hooks.end?.(audio);
      resolve();
    };
    const cut = () => { audio.pause(); done(); };
    signal.addEventListener('abort', cut, { once: true });
    audio.onended = done;
    audio.onerror = done;
    if (first) audio.addEventListener('playing', () => hooks.onVoice?.(), { once: true });
    hooks.start?.(audio, clip);
    audio.play().catch(done);
  });
}
