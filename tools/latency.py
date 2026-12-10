"""Send-to-first-voice latency of a voice call, measured through the running bridge.

    python tools/latency.py [--bridge http://127.0.0.1:8001] [--persona <id>] [--voice default]

Each prompt goes to /api/chat (as that persona, if given), then the reply's first segment to /api/tts: the time to
the first clip is when a voice call would start speaking. The page logs the same measurement for every reply in the
browser console ("[latency] ..."), which also counts decoding and starting playback. A video call adds the video's
own lead (about 1.3 s on balanced; see the README).
"""
import argparse
import json
import statistics
import time
import urllib.request

PROMPTS = ["hey, how was your day?", "tell me something fun about cats", "I'm tired after work today",
           "what should we do this weekend?", "do you like rainy days?"]


def post(url, payload, timeout=120):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return time.perf_counter() - t, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bridge", default="http://127.0.0.1:8001")
    ap.add_argument("--persona", default="", help="a persona's id: its character, and its voice unless --voice")
    ap.add_argument("--voice", default="", help="a voice name (default: the persona's English voice, or 'default')")
    args = ap.parse_args()
    voice = args.voice or args.persona or "default"
    rows = []
    for prompt in PROMPTS:
        t_chat, chat = timed(lambda: json.load(post(args.bridge + "/api/chat", {"text": prompt, "persona": args.persona})))
        t_voice, _ = timed(lambda: post(args.bridge + "/api/tts", {"text": chat["segments"][0], "voice": voice}).read())
        rows.append((t_chat, t_chat + t_voice))
        print(f"{prompt[:32]:32}  reply {t_chat:.2f} s + first clip {t_voice:.2f} s", flush=True)
    total = [t for _, t in rows]
    print(f"\nfirst voice median {statistics.median(total):.2f} s (min {min(total):.2f}, max {max(total):.2f}), "
          f"reply median {statistics.median(c for c, _ in rows):.2f} s")


if __name__ == "__main__":
    main()
