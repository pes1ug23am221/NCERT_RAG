# agent/profile.py
"""Milestone 4a student profile persistence.

Stores the student's ``grade``, ``subject`` and ``stream`` in a small JSON
file at ``~/.ncert_rag/profile.json`` and merges it with per-session
overrides (router/pipeline will pass session overrides so one student can
ask cross-grade or cross-subject questions without rewriting the file).

All print() output is ASCII-only (Windows cp1252 safety).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

PROFILE_DIR = Path.home() / ".ncert_rag"
PROFILE_PATH = PROFILE_DIR / "profile.json"

PROFILE_FIELDS = ("grade", "subject", "stream")


def _default_profile() -> dict:
    return {"grade": None, "subject": None, "stream": None}


def load_profile(path: str | os.PathLike | None = None) -> dict:
    """Load the persisted profile. Missing/corrupt file -> default profile."""
    p = Path(path) if path is not None else PROFILE_PATH
    profile = _default_profile()
    if not p.is_file():
        return profile
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return profile
    if isinstance(data, dict):
        for field in PROFILE_FIELDS:
            if field in data:
                profile[field] = data[field]
    return profile


def save_profile(profile: dict,
                 path: str | os.PathLike | None = None) -> dict:
    """Persist ``profile`` (only known fields, atomic write). Returns it."""
    p = Path(path) if path is not None else PROFILE_PATH
    clean = _default_profile()
    for field in PROFILE_FIELDS:
        if field in profile:
            clean[field] = profile[field]
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(clean, f, indent=2, ensure_ascii=True)
            f.write("\n")
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return clean


def update_profile(fields: dict,
                   path: str | os.PathLike | None = None) -> dict:
    """Merge ``fields`` into the persisted profile and save it."""
    profile = load_profile(path)
    for field in PROFILE_FIELDS:
        if field in fields and fields[field] is not None:
            profile[field] = fields[field]
    return save_profile(profile, path)


def effective_profile(overrides: dict | None = None,
                      path: str | os.PathLike | None = None) -> dict:
    """Persistent profile merged with per-session ``overrides``.

    A non-None override wins for that session only; the file is untouched.
    """
    profile = load_profile(path)
    if overrides:
        for field in PROFILE_FIELDS:
            if field in overrides and overrides[field] is not None:
                profile[field] = overrides[field]
    return profile
