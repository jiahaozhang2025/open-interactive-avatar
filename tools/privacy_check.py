"""Keeps personal things out of git: run by the pre-commit hook (tools/git-hooks/pre-commit) on what is staged, or by
hand on the whole tree.

    python tools/privacy_check.py            the staged changes (what the next commit would add)
    python tools/privacy_check.py --all      every tracked and untracked, not ignored, file

It fails, naming the file and line, on:
  - a private term: the ids, names and short names of the personas in your private personas.json, and each line of
    private-terms.txt next to it (your own name, places, anything else; # starts a comment). Both stay in your
    private folder (private/ by default, which git ignores), so the list itself is never committed. Matched as whole
    words, ignoring case.
    More private folders can be read for terms the same way, each one's personas.json and private-terms.txt: list
    them in config.json as "privacy_check": {"also": ["../somewhere", ...]}, paths from the repo root (or absolute).
  - your home folder's path (C:/Users/<you>, /home/<you>), and your git email.
  - a file under a private path (private/, personas.json, secrets/, assets/voices/yours/, config.json) or with a
    key-like name.
  - an image, audio or video file (photos and voices are personal more often than not), or any file over 2 MB.
    Add such a file anyway by naming it in tools/privacy_allow.txt (a path or glob per line), after looking at it.
A line that only looks like a private term (a common word that is also a persona's name) passes when it has
"privacy-ok" in it, as a comment.

A commit that has to go through regardless: git commit --no-verify (then say why in the message).
"""
from __future__ import annotations

import fnmatch
import getpass
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.config import CONFIG, PRIVATE  # noqa: E402

MEDIA = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".heic", ".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac",
         ".aac", ".mp4", ".mov", ".webm", ".mkv", ".avi", ".zip", ".npz", ".pt", ".pth", ".safetensors", ".onnx", ".bin"}
PRIVATE_PATHS = ["private/*", "personas.json", "*/personas.json", "secrets/*", "*/secrets/*", "assets/voices/yours/*",
                 "config.json", "*.key", "*api_key*", "*api-key*", "*token*.txt", ".env", "*.env"]
MAX_BYTES = 2 * 1024 * 1024
SKIP = {"tools/privacy_check.py"}   # this file names patterns, not terms


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace").stdout


def folders() -> list[Path]:
    """The private folders: yours, and those config.json's "privacy_check": {"also": [...]} names (from the repo root)."""
    also = (CONFIG.get("privacy_check") or {}).get("also") or []
    return [PRIVATE, *((ROOT / str(f)).resolve() for f in ([also] if isinstance(also, str) else also))]


def terms() -> list[str]:
    """The private words: from the personas files and private-terms.txt in the private folders (git ignores them)."""
    found: set[str] = set()
    private = folders()
    for file in {*(f / "personas.json" for f in private), *([Path(os.environ["OPEN_AVATAR_PERSONAS"])]
                                                           if os.environ.get("OPEN_AVATAR_PERSONAS") else [])}:
        file = (file if file.is_absolute() else ROOT / file).resolve()
        if not file.is_file() or (file.is_relative_to(ROOT) and not any(file.is_relative_to(f) for f in private)):
            continue                     # the examples in the repo aren't private
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for p in data if isinstance(data, list) else data.get("personas", []):
            if not isinstance(p, dict):
                continue
            found.add(str(p.get("id", "")))
            for key in ("name", "short"):
                for value in (p.get(key) or {}).values():
                    found.add(str(value))
                    found.update(str(value).split())          # first and last names on their own
    for extra in (f / "private-terms.txt" for f in private):
        if not extra.is_file():
            continue
        for line in extra.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                found.add(line)
    user = getpass.getuser()
    if len(user) > 2:
        found.update({f"Users\\{user}", f"Users/{user}", f"/home/{user}"})
    email = git("config", "user.email").strip()
    if email:
        found.add(email)
    return sorted(t for t in found if len(t) >= 3 or re.search(r"[^\x00-\x7f]", t))


def pattern(words: list[str]) -> re.Pattern | None:
    if not words:
        return None
    parts = []
    for w in sorted(words, key=len, reverse=True):
        e = re.escape(w)
        # whole words for Latin text; CJK names have no spaces around them
        parts.append(e if re.search(r"[^\x00-\x7f]", w) else rf"(?<![A-Za-z0-9]){e}(?![A-Za-z0-9])")
    return re.compile("|".join(parts), re.IGNORECASE)


def allowed() -> list[str]:
    f = ROOT / "tools" / "privacy_allow.txt"
    if not f.is_file():
        return []
    return [l.split("#", 1)[0].strip() for l in f.read_text(encoding="utf-8").splitlines() if l.split("#", 1)[0].strip()]


def check(files: dict[str, str | None], sizes: dict[str, int]) -> list[str]:
    """files: path -> its text to search (the added lines when staged), or None for a binary file."""
    allow, regex, problems = allowed(), pattern(terms()), []
    ok = lambda path: any(fnmatch.fnmatch(path, g) for g in allow)
    for path, text in files.items():
        if path in SKIP:
            continue
        if any(fnmatch.fnmatch(path.lower(), g) for g in PRIVATE_PATHS):
            problems.append(f"{path}: a private file")
            continue
        if not ok(path):
            if Path(path).suffix.lower() in MEDIA:
                problems.append(f"{path}: an image, audio, video or model file (check it isn't personal, then add it "
                                "to tools/privacy_allow.txt)")
            elif sizes.get(path, 0) > MAX_BYTES:
                problems.append(f"{path}: over 2 MB (add it to tools/privacy_allow.txt if it belongs)")
        if text and regex:
            for n, line in enumerate(text.splitlines(), 1):
                if "privacy-ok" not in line and (m := regex.search(line)):
                    problems.append(f"{path}:{n}: private term {m.group(0)!r}")
        if regex and regex.search(path):
            problems.append(f"{path}: private term in the file name")
    return problems


def staged() -> tuple[dict[str, str | None], dict[str, int]]:
    files, sizes = {}, {}
    out = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split("\0")
    for path in filter(None, out):
        size = git("cat-file", "-s", f":{path}").strip()
        sizes[path] = int(size) if size.isdigit() else 0
        diff = git("diff", "--cached", "-U0", "--no-color", "--", path)
        if "Binary files" in diff and "\n+" not in diff:
            files[path] = None
        else:
            files[path] = "\n".join(l[1:] for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++"))
    return files, sizes


def everything() -> tuple[dict[str, str | None], dict[str, int]]:
    files, sizes = {}, {}
    for path in filter(None, git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")):
        f = ROOT / path
        if not f.is_file():
            continue
        sizes[path] = f.stat().st_size
        data = f.read_bytes()
        files[path] = None if b"\0" in data[:8000] else data.decode("utf-8", "replace")
    return files, sizes


def main() -> int:
    files, sizes = everything() if "--all" in sys.argv else staged()
    problems = check(files, sizes)
    if not problems:
        if "--all" in sys.argv:
            print(f"privacy check: {len(files)} files, nothing personal found")
        return 0
    print("privacy check: these look personal, so they shouldn't go into git:", file=sys.stderr)
    for p in problems[:200]:
        print("  " + p, file=sys.stderr)
    if len(problems) > 200:
        print(f"  ... and {len(problems) - 200} more", file=sys.stderr)
    print("Fix them, or allow a file in tools/privacy_allow.txt; to commit anyway: git commit --no-verify",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
