"""Settings from config.json (or config.example.json when there is none), read once at startup."""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _secret(value: str) -> str:
    """An api_key kept out of config.json: "file:private/secrets/xai.txt" (a path from the repo root, or an absolute
    one) or "env:XAI_API_KEY"; anything else is the key itself. Only the file or variable's name is ever printed."""
    kind, _, name = value.partition(":")
    if kind not in ("file", "env"):
        return value
    try:
        key = (ROOT / name).read_text(encoding="utf-8-sig") if kind == "file" else os.environ.get(name, "")
    except OSError:
        key = ""
    if not key.strip():
        print(f"[config] api_key {value!r} is missing or empty")
    return key.strip()


def _resolve_keys(node) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "api_key" and isinstance(v, str):
                node[k] = _secret(v)
            else:
                _resolve_keys(v)


def _load() -> dict:
    for name in ("config.json", "config.example.json"):
        path = ROOT / name
        if path.exists():
            config = json.loads(path.read_text(encoding="utf-8-sig"))
            _resolve_keys(config)
            return config
    return {}


CONFIG = _load()

# Your own files, kept out of git: personas.json, the characters' photos, voices and video faces, and key files.
# OPEN_AVATAR_PRIVATE or config.json's "private_dir" (from the repo root) names it; private/ in the repo (git-ignored)
# by default. Nothing needs it: without it the app uses the examples that come with it.
PRIVATE = (ROOT / (os.environ.get("OPEN_AVATAR_PRIVATE") or CONFIG.get("private_dir") or "private")).resolve()


def section(cls, name: str):
    """The dataclass `cls` filled from the config section `name`; missing keys keep their defaults,
    unknown keys are ignored."""
    values = CONFIG.get(name, {})
    return cls(**{f.name: values[f.name] for f in dataclasses.fields(cls) if f.name in values})
