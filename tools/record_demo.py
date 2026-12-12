"""Records a demo of a video call: the page in Microsoft Edge (or Chrome), picture and sound, while a script types
your side of the conversation.

    python tools/record_demo.py demos/tutor.txt [--url http://127.0.0.1:8001] [--out demos/tutor.mp4]

The script is a text file: `# persona: <id>` and `# lang: en|zh` at the top, then one message per line (`pause 3`
waits 3 s, other `#` lines are comments). The page starts the character's video call, the recording starts once they
pick up, each line is typed once they have finished speaking, and it stops a moment after the last reply.

The picture (--capture window, the default on Windows) is the browser's window, recorded by Windows (ffmpeg's
gfxcapture) at --scale times the page's size (1600x900 at 1.25), every frame the page draws, and encoded on an NVIDIA
GPU when there is one. The sound is the page's own tab (getDisplayMedia with preferCurrentTab, accepted by
--auto-accept-this-tab-capture), recorded with a small picture of the tab, by which the window's picture is put in
step with it: the motion in the two pictures is matched. Afterwards it says how many times a second the face changed,
of the video's 25: a take under about 22 is jerky and worth recording again.
--capture tab records the tab alone, as before: the browser then drops frames whenever its encoder falls behind (to
12-15 a second in some takes), and the page is recorded at 1280x720.

It needs the Playwright package (pip install playwright) but no browser download: it drives the Chrome or Edge you
have (--browser). ffmpeg writes an MP4 (H.264 and AAC) of nearly the recording's quality: cut and compress it from
there for the README (it prints when each line is typed).

The video call runs the deployed Modal app, which is billed while it is up: the page's container is shut down a
minute after the page closes, as in the app.

A locked screen can't be recorded, so it starts only on an unlocked one and keeps the display on (Windows) until it
is done: otherwise the display turns off during the --settle wait and the session locks.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from playwright.sync_api import sync_playwright

TYPE_DELAY_MS = 45          # between typed characters, so the typing reads as typing
QUIET_S = 2.0               # the character counts as done after this long without speaking
REPLY_TIMEOUT_S = 90        # the longest a reply may take to start being said
VIEW = {"width": 1280, "height": 720}

START = """async ([video, mimeType, bits]) => {
  const stream = await navigator.mediaDevices.getDisplayMedia({video, audio: true, preferCurrentTab: true});
  const rec = new MediaRecorder(stream, {mimeType, videoBitsPerSecond: bits});
  window.__parts = []; window.__rec = rec;
  rec.ondataavailable = (e) => e.data.size && window.__parts.push(e.data);
  rec.start(1000);
  return stream.getTracks().map((t) => t.kind);
}"""
# the tab alone: picture and sound. With the window's picture, the tab's is small and cheap: it only puts the two in step
TAB = [{"frameRate": 30}, "video/webm;codecs=vp9,opus", 6e6]
REFERENCE = [{"frameRate": 30, "width": {"max": 640}, "height": {"max": 360}}, "video/webm;codecs=vp8,opus", 1.5e6]
MARKS = """(on) => {
  for (const [id, css] of [['__rec_tl', 'left:0;top:0;background:#f0f'], ['__rec_br', 'right:0;bottom:0;background:#00f']]) {
    document.getElementById(id)?.remove();
    if (!on) continue;
    const d = document.createElement('div'); d.id = id;
    d.style.cssText = 'position:fixed;width:16px;height:16px;z-index:2147483647;' + css;
    document.body.appendChild(d);
  }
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


def ffmpeg_has(kind: str, name: str) -> bool:
    out = subprocess.run(["ffmpeg", "-hide_banner", f"-{kind}"], capture_output=True, text=True).stdout
    return f" {name} " in out


def fit_window(context, page, view: dict) -> None:
    """Sizes the browser's window so the page inside it is exactly view (CSS pixels)."""
    cdp = context.new_cdp_session(page)
    wid = cdp.send("Browser.getWindowForTarget")["windowId"]
    for _ in range(5):
        w, h = page.evaluate("[innerWidth, innerHeight]")
        if (w, h) == (view["width"], view["height"]):
            return
        b = cdp.send("Browser.getWindowBounds", {"windowId": wid})["bounds"]
        cdp.send("Browser.setWindowBounds", {"windowId": wid, "bounds": {
            "left": 0, "top": 0, "width": b["width"] + view["width"] - w, "height": b["height"] + view["height"] - h}})
        time.sleep(0.5)
    sys.exit(f"the page is {w}x{h}, not {view['width']}x{view['height']}: the window doesn't fit on the screen at "
             "this --scale (try a smaller one)")


def window_handle(page) -> int:
    """The browser window's handle, found by a title only it has for a moment."""
    token = f"record-demo-{time.time_ns()}"
    title = page.evaluate("(t) => { const old = document.title; document.title = t; return old; }", token)
    time.sleep(0.5)
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def visit(hwnd, _):
        n = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        ctypes.windll.user32.GetWindowTextW(hwnd, buf, n + 1)
        if token in buf.value and ctypes.windll.user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True
    ctypes.windll.user32.EnumWindows(visit, 0)
    page.evaluate("(t) => { document.title = t; }", title)
    if not found:
        sys.exit("couldn't find the browser's window to record")
    return found[0]


def grab(hwnd: int, crop: str = "") -> np.ndarray:
    """One frame of the window (RGB)."""
    png = subprocess.run(["ffmpeg", "-v", "error", "-filter_complex",
                          f"gfxcapture=hwnd={hwnd}:capture_cursor=0{crop},hwdownload,format=bgra", "-frames:v", "1",
                          "-f", "image2pipe", "-c:v", "png", "-"], capture_output=True, check=True).stdout
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         input=png, capture_output=True, check=True).stdout
    w, h = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3).astype(int)


def page_crop(page, hwnd: int, size: tuple[int, int], debug: Path, refit) -> str:
    """gfxcapture's crop options that leave the page alone, found by two marks in its corners. A minimized window
    has no picture: it is restored first (one behind other windows is fine). A page that isn't its size (the sharing
    bar came after the window was fitted) has the window fitted again (refit)."""
    for attempt in range(4):
        if ctypes.windll.user32.IsIconic(hwnd):
            ctypes.windll.user32.ShowWindow(hwnd, 9)        # SW_RESTORE
            time.sleep(1.0)
        page.evaluate(MARKS, True)
        time.sleep(0.5 + attempt)
        a = grab(hwnd)
        page.evaluate(MARKS, False)
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        tl = np.argwhere((r > 200) & (g < 60) & (b > 200))
        br = np.argwhere((r < 60) & (g < 60) & (b > 200))
        if not len(tl) or not len(br):
            continue
        top, left = tl.min(0)
        bottom, right = br.max(0) + 1
        if abs(right - left - size[0]) <= 20 and abs(bottom - top - size[1]) <= 20:   # the sharing frame covers ~7
            break
        print(f"  (the page is {right - left}x{bottom - top} on screen, not {size[0]}x{size[1]}: fitting again)",
              flush=True)
        refit()
    else:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                        f"{a.shape[1]}x{a.shape[0]}", "-i", "-", str(debug)], input=a.astype(np.uint8).tobytes())
        sys.exit(f"couldn't find the page at its size in the window's picture (minimized? see {debug})")
    if (right - left, bottom - top) != size:
        print(f"  (the page is {right - left}x{bottom - top} on screen, not {size[0]}x{size[1]})", flush=True)
    w, h = left + (right - left) // 2 * 2, top + (bottom - top) // 2 * 2       # even, for H.264
    return f":crop_left={left}:crop_top={top}:crop_right={a.shape[1] - w}:crop_bottom={a.shape[0] - h}"


class WindowRecorder:
    """The window's picture, every frame the page draws (up to 60 a second), into an MKV."""

    def __init__(self, hwnd: int, crop: str, path: Path):
        nvenc = ffmpeg_has("encoders", "h264_nvenc")
        codec = (["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", "15", "-b:v", "0"] if nvenc
                 else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "14"])
        self.path = path
        self.proc = subprocess.Popen(["ffmpeg", "-y", "-v", "info", "-filter_complex",
                                      f"gfxcapture=hwnd={hwnd}:capture_cursor=0:max_framerate=60{crop},"
                                      "hwdownload,format=bgra", *codec, "-fps_mode", "passthrough", str(path)],
                                     stdin=subprocess.PIPE, stderr=open(path.with_suffix(".log"), "w"))
        time.sleep(1.0)
        if self.proc.poll() is not None:
            sys.exit("ffmpeg couldn't record the window")

    def stop(self) -> None:
        self.proc.stdin.write(b"q")                         # ffmpeg finishes the file and stops
        self.proc.stdin.flush()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            sys.exit("ffmpeg didn't stop recording the window")


def motion(path: Path, rate: int = 100) -> np.ndarray:
    """How much the picture changes, rate times a second (a small grey copy of it, frame to frame)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=160:90,format=gray", "-r", str(rate),
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, 90, 160).astype(np.float32)
    return np.concatenate([[0], np.abs(np.diff(a, axis=0)).mean(axis=(1, 2))])


def offset(reference: Path, window: Path, rate: int = 100, most_s: float = 10) -> float:
    """Seconds by which the window's picture runs behind the tab's: matched by when the page changes in each."""
    a, b = motion(reference, rate), motion(window, rate)
    a, b = np.minimum(a, 5) - np.minimum(a, 5).mean(), np.minimum(b, 5) - np.minimum(b, 5).mean()
    lags = np.arange(-int(most_s * rate), int(most_s * rate) + 1)
    score = np.array([np.dot(a[max(0, -k):len(b) - k], b[max(0, k):max(0, k) + len(a[max(0, -k):len(b) - k])])
                      if len(a[max(0, -k):len(b) - k]) else 0 for k in lags])
    i = int(score.argmax())
    if 0 < i < len(score) - 1:                     # between two lags: the top of a parabola through the three
        y0, y1, y2 = score[i - 1:i + 2]
        i += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if y0 - 2 * y1 + y2 else 0
    return (lags[0] + i) / rate


def combine(webm: Path, screen: Path, out: Path, size: tuple[int, int], encode: list[str]) -> float:
    """The window's picture with the tab's sound, in step: from when the window's recording starts (it starts after
    the tab's), 60 frames a second, as the screen showed it. Returns how far apart they were."""
    lag = offset(webm, screen)
    inputs = (["-i", str(screen), "-ss", f"{-lag:.3f}", "-i", str(webm)] if lag < 0
              else ["-ss", f"{lag:.3f}", "-i", str(screen), "-i", str(webm)])
    subprocess.run(["ffmpeg", "-y", "-v", "error", *inputs, "-map", "0:v", "-map", "1:a", "-vf",
                    f"scale={size[0]}:{size[1]}:flags=lanczos", "-r", "60", "-shortest", *encode, str(out)], check=True)
    return lag


def face_rate(path: Path, view: dict) -> float:
    """Times a second the character's face changed: of the video's 25."""
    w, h = view["width"], view["height"]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf",
                          f"scale={w}:{h},crop=300:300:{int(w * 0.70)}:{int(h * 0.25)},scale=150:150,format=gray",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, 150, 150).astype(np.float32)
    fps = eval(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=r_frame_rate",
                               "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip())
    return float((np.abs(np.diff(a, axis=0)).mean(axis=(1, 2)) >= 0.15).sum() / (len(a) / fps))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("script", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--browser", default="chrome", choices=["chrome", "msedge"])
    ap.add_argument("--capture", default="window" if sys.platform == "win32" else "tab", choices=["window", "tab"],
                    help="record the browser's window (Windows) or only its tab (see above)")
    ap.add_argument("--scale", type=float, default=1.25, help="the page's pixels per CSS pixel with --capture window")
    ap.add_argument("--preset", default="balanced")
    ap.add_argument("--theme", default="light")
    ap.add_argument("--settle", type=float, default=0, help="seconds to wait after they pick up before recording: "
                    "the chat model in the video's container is up about 3.5 minutes after a cold start, and until "
                    "then the local one answers")
    args = ap.parse_args()
    meta, lines = script(args.script)
    out = args.out or args.script.with_suffix(".mp4")
    if args.capture == "window" and not ffmpeg_has("filters", "gfxcapture"):
        sys.exit("this ffmpeg can't record a window (no gfxcapture: it needs ffmpeg 8 on Windows): use --capture tab")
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
    window = args.capture == "window"
    flags = ["--auto-accept-this-tab-capture", "--autoplay-policy=no-user-gesture-required"]
    if window:      # a real window of the page's size, drawn at --scale, at the top left of the screen
        flags += [f"--force-device-scale-factor={args.scale}", "--window-position=0,0",
                  "--disable-features=TabCaptureBlueBorder",      # else a frame covers the page's edges
                  f"--window-size={VIEW['width'] + 16},{VIEW['height'] + 90}"]
    else:
        flags += [f"--window-size={VIEW['width'] + 40},{VIEW['height'] + 160}"]
    webm, screen = out.with_suffix(".webm"), out.with_suffix(".window.mkv")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.browser, headless=False, ignore_default_args=["--enable-automation"],
                                    args=flags)
        context = browser.new_context(no_viewport=True) if window else browser.new_context(viewport=VIEW)
        settings = {"lang": lang, "persona": pid, "videoCall": pid, "listen": "off", "micForCall": "",
                    "speakUp": "off", "theme": args.theme, "videoPreset": args.preset}
        context.add_init_script("".join(f"localStorage.setItem({k!r}, {v!r});" for k, v in settings.items()))
        page = context.new_page()
        page.on("console", lambda m: m.text.startswith("[latency]") and print("  " + m.text, flush=True))
        page.goto(args.url)
        if window:
            fit_window(context, page, VIEW)
        print(f"calling {pid} (a cold start takes 1-3 minutes)...", flush=True)
        # they picked up: the call screen's label is gone and the video's canvas is there
        page.wait_for_function("() => document.getElementById('ph').hidden && document.querySelector('#stage canvas')",
                               timeout=300_000, polling=500)
        if args.settle:
            print(f"waiting {args.settle:.0f} s for the container's chat model...", flush=True)
            time.sleep(args.settle)
        page.evaluate("() => document.getElementById('text').focus()")
        kinds = page.evaluate(START, REFERENCE if window else TAB)
        recorder = None
        if window:
            # sharing the tab adds a bar above the page and a frame around it: the window grows to keep the page its
            # size, and only the page is recorded
            time.sleep(1.0)
            fit_window(context, page, VIEW)
            hwnd = window_handle(page)
            crop = page_crop(page, hwnd, (round(VIEW["width"] * args.scale), round(VIEW["height"] * args.scale)),
                             out.with_suffix(".window.png"), lambda: fit_window(context, page, VIEW))
            recorder = WindowRecorder(hwnd, crop, screen)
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
        time.sleep(0.5)
        if recorder:
            recorder.stop()
        browser.close()

    webm.write_bytes(data)
    encode = ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
              "-movflags", "+faststart"]
    if window:
        size = (round(VIEW["width"] * args.scale) // 2 * 2, round(VIEW["height"] * args.scale) // 2 * 2)
        lag = combine(webm, screen, out, size, encode)
        print(f"the window's picture was {lag:+.3f} s from the tab's sound: put in step", flush=True)
        screen.unlink()
        screen.with_suffix(".log").unlink(missing_ok=True)
    else:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(webm), "-r", "30", *encode, str(out)], check=True)
    webm.unlink()
    rate = face_rate(out, VIEW)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB); the face changed {rate:.1f} times a second, of 25"
          + ("" if rate >= 22 else ": jerky, worth recording again (close what else is running)"))


if __name__ == "__main__":
    main()
