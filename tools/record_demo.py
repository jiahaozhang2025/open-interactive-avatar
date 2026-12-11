"""Records a demo of a video call: the page in Microsoft Edge (or Chrome), picture and sound, while a script types
your side of the conversation.

    python tools/record_demo.py demos/tutor.txt [--url http://127.0.0.1:8001] [--out demos/tutor.mp4]

The script is a text file: `# persona: <id>` and `# lang: en|zh` at the top, then one message per line (`pause 3`
waits 3 s, other `#` lines are comments). The page starts the character's video call, the recording starts once they
pick up, each line is typed once they have finished speaking, and it stops a moment after the last reply.

It records the page's own tab (getDisplayMedia with preferCurrentTab, accepted by Edge's
--auto-accept-this-tab-capture), so the sound and picture come from one clock and stay in sync. It needs the
Playwright package (pip install playwright) but no browser download: it drives the Edge or Chrome you have
(--browser chrome). ffmpeg turns the recording into an MP4 (H.264 and AAC) of nearly the
recording's quality: cut and compress it from there for the README (it prints when each line is typed).

The video call runs the deployed Modal app, which is billed while it is up: the page's container is shut down a
minute after the page closes, as in the app.

A locked screen can't be recorded, so it starts only on an unlocked one and keeps the display on (Windows) until it
is done: otherwise the display turns off during the --settle wait and the session locks.
"""
from __future__ import annotations

import argparse
import base64
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

TYPE_DELAY_MS = 45          # between typed characters, so the typing reads as typing
QUIET_S = 2.0               # the character counts as done after this long without speaking
REPLY_TIMEOUT_S = 90        # the longest a reply may take to start being said
VIEW = {"width": 1280, "height": 720}

START = """async () => {
  const stream = await navigator.mediaDevices.getDisplayMedia({video: {frameRate: 30}, audio: true, preferCurrentTab: true});
  const rec = new MediaRecorder(stream, {mimeType: 'video/webm;codecs=vp9,opus', videoBitsPerSecond: 6e6});
  window.__parts = []; window.__rec = rec;
  rec.ondataavailable = (e) => e.data.size && window.__parts.push(e.data);
  rec.start(1000);
  return stream.getTracks().map((t) => t.kind);
}"""
STOP = """async () => {
  const rec = window.__rec; rec.stop(); await new Promise((r) => rec.onstop = r);
  rec.stream.getTracks().forEach((t) => t.stop());
  window.__blob = new Blob(window.__parts, {type: 'video/webm'});
  return window.__blob.size;
}"""
CHUNK = """async ([at, n]) => {
  const b = new Uint8Array(await window.__blob.slice(at, at + n).arrayBuffer()); let s = '';
  for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode(...b.subarray(i, i + 32768));
  return btoa(s);
}"""
SPEAKING = "() => { const b = document.querySelector('[data-act=\"stop\"]'); return !!b && !b.disabled; }"


def script(path: Path) -> tuple[dict, list[str]]:
    meta, lines = {}, []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("#"):
            key, _, value = line[1:].partition(":")
            if value.strip():
                meta[key.strip()] = value.strip()
        elif line:
            lines.append(line)
    if "persona" not in meta:
        sys.exit(f"{path}: no '# persona: <id>' line")
    return meta, lines


def wait_done(page) -> None:
    """Until the character has started speaking and then been quiet for QUIET_S."""
    start = time.time()
    while not page.evaluate(SPEAKING):
        if time.time() - start > REPLY_TIMEOUT_S:
            print("  (no reply was said)", flush=True)
            return
        time.sleep(0.2)
    quiet = None
    while True:
        if page.evaluate(SPEAKING):
            quiet = None
        elif quiet is None:
            quiet = time.time()
        elif time.time() - quiet >= QUIET_S:
            return
        time.sleep(0.2)


def keep_display_on(on: bool) -> None:
    """On Windows, keep the display on while recording: when it turns off the session locks, and a locked screen
    can't be recorded (the browser doesn't start, or getDisplayMedia fails with 'Could not start video source')."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x1, 0x2
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED if on else 0))


def screen_locked() -> bool:
    """Windows shows LogonUI while the session is locked."""
    if sys.platform != "win32":
        return False
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq LogonUI.exe", "/NH"], capture_output=True, text=True).stdout
    return "LogonUI.exe" in out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("script", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--browser", default="msedge", choices=["msedge", "chrome"])
    ap.add_argument("--preset", default="balanced")
    ap.add_argument("--theme", default="light")
    ap.add_argument("--settle", type=float, default=0, help="seconds to wait after they pick up before recording: "
                    "the chat model in the video's container is up about 3.5 minutes after a cold start, and until "
                    "then the local one answers")
    args = ap.parse_args()
    meta, lines = script(args.script)
    out = args.out or args.script.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    pid, lang = meta["persona"], meta.get("lang", "en")
    if screen_locked():
        sys.exit("the screen is locked: unlock it first (a locked screen can't be recorded)")
    keep_display_on(True)
    try:
        record(args, pid, lang, lines, out)
    finally:
        keep_display_on(False)


def record(args, pid: str, lang: str, lines: list[str], out: Path) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.browser, headless=False, ignore_default_args=["--enable-automation"], args=[
            "--auto-accept-this-tab-capture", "--autoplay-policy=no-user-gesture-required",
            f"--window-size={VIEW['width'] + 40},{VIEW['height'] + 160}"])
        context = browser.new_context(viewport=VIEW)
        settings = {"lang": lang, "persona": pid, "videoCall": pid, "listen": "off", "micForCall": "",
                    "speakUp": "off", "theme": args.theme, "videoPreset": args.preset}
        context.add_init_script("".join(f"localStorage.setItem({k!r}, {v!r});" for k, v in settings.items()))
        page = context.new_page()
        page.on("console", lambda m: m.text.startswith("[latency]") and print("  " + m.text, flush=True))
        page.goto(args.url)
        print(f"calling {pid} (a cold start takes 1-3 minutes)...", flush=True)
        # they picked up: the call screen's label is gone and the video's canvas is there
        page.wait_for_function("() => document.getElementById('ph').hidden && document.querySelector('#stage canvas')",
                               timeout=300_000, polling=500)
        if args.settle:
            print(f"waiting {args.settle:.0f} s for the container's chat model...", flush=True)
            time.sleep(args.settle)
        page.evaluate("() => document.getElementById('text').focus()")
        kinds = page.evaluate(START)
        t0 = time.time()
        print(f"recording ({', '.join(kinds)})", flush=True)
        time.sleep(1.5)
        for line in lines:
            if line.startswith("pause "):
                time.sleep(float(line.split()[1]))
                continue
            print(f"[{time.time() - t0:5.1f} s] > {line}", flush=True)
            page.click("#text")
            page.keyboard.type(line, delay=TYPE_DELAY_MS)
            time.sleep(0.4)
            page.keyboard.press("Enter")
            wait_done(page)
            time.sleep(0.6)
        time.sleep(1.0)
        size = page.evaluate(STOP)
        data = b"".join(base64.b64decode(page.evaluate(CHUNK, [at, 4 << 20])) for at in range(0, size, 4 << 20))
        browser.close()

    webm = out.with_suffix(".webm")
    webm.write_bytes(data)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(webm), "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                    str(out)], check=True)
    webm.unlink()
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
