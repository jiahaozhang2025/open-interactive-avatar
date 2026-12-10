// Hands-free listening: with the mic on, the page streams it to the bridge (/api/listen), which notices when you start and stop
// talking and transcribes it on this machine (Silero VAD and faster-whisper); no audio goes to a cloud service.
// The browser's echo cancellation keeps the character's voice out of the mic, and while they speak the bridge needs
// more speech before it counts as you talking over them. Headphones keep them out entirely.
import { pref, setPref } from './prefs.js';

// The mic averaged down to 16 kHz and sent as int16, 128 ms at a time.
const WORKLET = `
class Pcm16 extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 16000;
    this.pos = 0; this.sum = 0; this.n = 0;
    this.out = new Int16Array(2048); this.k = 0;
  }
  process([input]) {
    const ch = input[0];
    for (let i = 0; ch && i < ch.length; i++) {
      this.sum += ch[i]; this.n++;
      if (++this.pos < this.step) continue;
      this.pos -= this.step;
      this.out[this.k++] = Math.max(-1, Math.min(1, this.sum / this.n)) * 32767;
      this.sum = 0; this.n = 0;
      if (this.k === this.out.length) {
        this.port.postMessage(this.out.buffer, [this.out.buffer]);
        this.out = new Int16Array(2048); this.k = 0;
      }
    }
    return true;
  }
}
registerProcessor('pcm16', Pcm16);`;

// onState(on): listening or not, for the page to show. onSpeech: you started talking. onText(text): what you said.
// onNoise: it was nothing after all.
// language: what you speak, for the transcription (en or zh)
export function setupMic({ language, onState, onSpeech, onText, onNoise, onError }) {
  let ws = null, ctx = null, stream = null, on = false;

  async function start() {
    setPref('listen', 'on');
    on = true;
    onState?.(true);
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
    } catch (err) {
      stop();
      onError?.(err.name === 'NotAllowedError' ? 'not allowed' : err.message);
      return;
    }
    ctx = new AudioContext();
    await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' })));
    const node = new AudioWorkletNode(ctx, 'pcm16');
    const mute = ctx.createGain();
    mute.gain.value = 0;
    ctx.createMediaStreamSource(stream).connect(node).connect(mute).connect(ctx.destination);
    if (ctx.state === 'suspended') {     // started on page load: the browser lets audio run after a click or key
      const resume = () => ctx?.resume();
      for (const type of ['pointerdown', 'keydown']) document.addEventListener(type, resume, { once: true });
    }

    const sock = ws = new WebSocket(`${location.origin.replace(/^http/, 'ws')}/api/listen?language=${language || ''}`);
    sock.binaryType = 'arraybuffer';
    let ready = false;
    node.port.onmessage = (e) => { if (ready && sock.readyState === WebSocket.OPEN) sock.send(e.data); };
    sock.onmessage = (m) => {
      const e = JSON.parse(m.data);
      if (e.type === 'ready') {
        ready = true;
      } else if (e.type === 'speech') {
        onSpeech?.();
      } else if (e.type === 'text') {
        if (e.text) onText(e.text);
        else onNoise?.();
      } else if (e.type === 'error') {
        onError?.(e.error);
      }
    };
    sock.onclose = () => {
      if (ws !== sock) return;      // stopped here
      stop(false);
      onError?.('the bridge closed the connection');
    };
  }

  function stop(remember = true) {
    if (remember) setPref('listen', 'off');
    on = false;
    onState?.(false);
    const closing = ws;
    ws = null;
    closing?.close();
    stream?.getTracks().forEach((t) => t.stop());
    ctx?.close();
    stream = ctx = null;
    onNoise?.();
  }

  if (pref('listen', 'off') === 'on') start();
  return {
    get on() { return on; },
    toggle: () => (on ? stop() : start()),
    characterSpeaking(speaking) {   // the character started or stopped speaking
      if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ speaking }));
    },
  };
}
