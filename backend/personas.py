"""The characters, each a contact in the app (personas.json): their names and profile in English and Chinese, their
character for the chat model, their voice in each language, and the face their video call animates. Yours are in your
private folder (config.PRIVATE: private/personas.json by default), kept out of git, with their photos and voice
clips next to it; personas.example.json, the example, is read when there is none."""
from __future__ import annotations

import json
import os
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path

from .config import CONFIG, PRIVATE, ROOT

STYLE = ("Reply in 1-3 short sentences (under 60 words), as in a chat, so your voice keeps pace. Stay in character. "
         "You may add a short action or description in asterisks, in the third person and in the language of your "
         "reply (*leans back with a smile*); it is shown, not said, so keep everything else to the words you say "
         "aloud. Your voice is made from those words alone, so let how you feel be heard in them too, the way people "
         "talk: a laugh (\"haha\", \"hehe\"), a sigh or a pause (\"mm...\", \"oh...\"), an exclamation, a word drawn out (\"sooo\"), when it fits; not in every reply.")
LANGUAGE = {"en": "Always reply in English.",
            "zh": "Always reply in Simplified Chinese (简体中文), naturally, as a native speaker would."}


@dataclass
class Persona:
    id: str
    name: dict                      # {"en": ..., "zh": ...}, as are short and profile
    short: dict
    profile: dict                   # per language: age, region, work, status (their signature) and intro
    voice: dict                     # per language: a voice as in voices/<name>/voice.json (cloned, or Kokoro)
    prompt: str                     # the character, for the chat model
    color: str = "#8a8f98"          # the initial's background, until there is a photo
    photo: str = ""                 # the profile picture: /yours/photos/<file> (your private photos/), or /assets/...
    photos: list = field(default_factory=list)
    video_face: str = ""            # the photo the video call animates, if not the photo (a square face works best)

    def system(self, language: str) -> str:
        return f"{self.prompt} {STYLE} {LANGUAGE.get(language, LANGUAGE['en'])}"

    def voice_names(self) -> dict:
        """The voices as the bridge's TTS knows them (registered by the server at start)."""
        return {"en": self.id, "zh": f"{self.id}-zh"}

    def public(self) -> dict:
        """What the page shows: everything but the character prompt, and only the photos that exist yet."""
        keys = ("id", "color", "name", "short", "profile")
        return {**{k: getattr(self, k) for k in keys}, "voices": self.voice_names(),
                "photo": self.photo if _exists(self.photo) else "", "photos": [p for p in self.photos if _exists(p)],
                "video_face": self.face(), "problems": self.problems()}

    def problems(self) -> list[str]:
        """The files the character names that aren't there (each as shown to you, from your private folder), so the
        page can say so instead of quietly showing the initial or using the stand-in voice."""
        missing = [url for url in (self.photo, self.video_face, *self.photos) if url and not _exists(url)]
        for spec in self.voice.values():
            for key in ("clone", "cosyvoice"):
                ref = spec.get(key, {}).get("reference") if isinstance(spec, dict) and isinstance(spec.get(key), dict) else None
                if ref and not Path(ref).is_file():
                    missing.append(ref)
        return list(dict.fromkeys(shown(m) for m in missing))

    def face(self) -> str:
        """The photo the video call animates: the video_face, else the photo; "" when neither exists."""
        return next((url for url in (self.video_face, self.photo) if _exists(url)), "")


def shown(file: str) -> str:
    """A file as you'd find it: from your private folder, the personas file's or the repo (voices/<name>.wav), or as
    it is."""
    p = local_file(file) or (Path(file) if not file.startswith("/") else None)
    if p:
        for base in (PRIVATE, path().parent, ROOT):
            try:
                return p.resolve().relative_to(base.resolve()).as_posix()
            except ValueError:
                pass
    return file


# the URLs the bridge serves photos at, and the folders behind them
PHOTO_DIRS = {"/yours/photos/": PRIVATE / "photos", "/assets/": ROOT / "assets"}


def local_file(url: str) -> Path | None:
    """The file behind a photo URL the bridge serves (/yours/photos/... or /assets/...), if it is one of those."""
    for prefix, folder in PHOTO_DIRS.items():
        if isinstance(url, str) and url.startswith(prefix):
            path = (folder / url[len(prefix):]).resolve()
            return path if path.is_relative_to(folder.resolve()) else None
    return None


def _exists(url: str) -> bool:
    """A photo the bridge serves is on disk; any other URL (https://...) is taken as it is."""
    if not isinstance(url, str) or not url:
        return False
    path = local_file(url)
    return path.is_file() if path else not url.startswith("/")


EXAMPLE = ROOT / "personas.example.json"


def path() -> Path:
    """Your own file, kept out of git (personas.json in your private folder, or persona.file from the repo root), or
    personas.example.json when there is none; OPEN_AVATAR_PERSONAS names another."""
    if os.environ.get("OPEN_AVATAR_PERSONAS"):
        return ROOT / os.environ["OPEN_AVATAR_PERSONAS"]
    named = CONFIG.get("persona", {}).get("file")
    yours = (ROOT / named).resolve() if named else PRIVATE / "personas.json"
    return yours if yours.is_file() else EXAMPLE


def _clip_paths(voice: dict, folder: Path) -> None:
    """A voice's clip (clone or cosyvoice "reference") is a path from the personas file's folder; it becomes an
    absolute one, so the rest of the bridge finds it wherever that file is."""
    for spec in voice.values():
        for key in ("clone", "cosyvoice"):
            ref = spec.get(key, {}).get("reference") if isinstance(spec, dict) and isinstance(spec.get(key), dict) else None
            if ref and not Path(ref).is_absolute():
                near = folder / ref   # (a path from the repo root, as files once had, still works)
                spec[key]["reference"] = str((near if near.exists() or not (ROOT / ref).exists() else ROOT / ref).resolve())


def set_photo(persona: str, url: str, file: Path | None = None) -> None:
    """Makes url the character's photo in the personas file (as chosen in the album). The video call animates it
    too: a video_face of its own is dropped. The rest of the file is kept as it is, but for its layout."""
    file = file or path()
    data = json.loads(file.read_text(encoding="utf-8"))
    entries = data.get("personas", []) if isinstance(data, dict) else data
    entry = next((e for e in entries if isinstance(e, dict) and str(e.get("id")) == persona), None)
    if entry is None:
        raise KeyError(persona)
    entry["photo"] = url
    entry.pop("video_face", None)
    part = file.with_name(f"{file.name}.part")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(part, file)


def load(file: Path | None = None) -> dict[str, Persona]:
    """The contacts in the file. One that doesn't fit is left out, with a note saying which and why, rather than
    keeping the bridge from starting; a file that isn't valid JSON gives none."""
    file = file or path()
    try:
        entries = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        where = f" (line {e.lineno}, column {e.colno}: {e.msg})" if isinstance(e, json.JSONDecodeError) else f": {e}"
        print(f"[personas] couldn't read {file.name}{where}, so there are no contacts from it", flush=True)
        return {}
    if isinstance(entries, dict):
        entries = entries.get("personas", [])
    known = {f.name: f for f in fields(Persona)}
    needed = {n for n, f in known.items() if f.default is MISSING and f.default_factory is MISSING}
    out = {}
    for i, entry in enumerate(entries if isinstance(entries, list) else [], 1):
        who = f"contact {i} ({entry.get('id', 'no id')})" if isinstance(entry, dict) else f"contact {i}"
        if not isinstance(entry, dict) or (missing := needed - entry.keys()):
            print(f"[personas] {file.name}: {who} left out, as it has no "
                  f"{', '.join(sorted(missing)) if isinstance(entry, dict) else 'fields'}", flush=True)
            continue
        if extra := entry.keys() - known.keys():
            print(f"[personas] {file.name}: {who}: {', '.join(sorted(extra))} not used", flush=True)
        p = Persona(**{k: v for k, v in entry.items() if k in known})
        bad = [k for k in ("name", "short", "profile", "voice") if not isinstance(getattr(p, k), dict)]
        if bad or not isinstance(p.prompt, str):
            print(f"[personas] {file.name}: {who} left out: {', '.join(bad) or 'prompt'} isn't in the right form "
                  "(see personas.example.json)", flush=True)
            continue
        _clip_paths(p.voice, file.resolve().parent)
        out[str(p.id)] = p
    return out

