"""Production installs exact versions, never "whatever is newest".

Render builds with no cache, so every deploy re-resolved loose ranges
(librosa>=0.9, unpinned soundfile/pretty_midi/...) and a floating base
image. Any of those could change transcription or generation output, or
break Basic Pitch silently, as setuptools 81 did (#55).
"""

from __future__ import annotations

import re
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
LOCK = BACKEND_DIR / "requirements.lock.txt"


def _requirement_lines() -> list[str]:
    lines = []
    for raw in LOCK.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            lines.append(line)
    return lines


def test_every_locked_requirement_is_an_exact_pin() -> None:
    loose = [line for line in _requirement_lines()
             if not re.match(r"^[A-Za-z0-9_.\[\],-]+==[^=<>~!]+(\s*;.*)?$", line)]
    assert not loose, f"not exact pins: {loose}"


def test_lock_covers_every_top_level_requirement() -> None:
    def name(req: str) -> str:
        return re.split(r"[\[=<>~!;\s]", req, maxsplit=1)[0].lower().replace("_", "-")

    top = set()
    for raw in (BACKEND_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            top.add(name(line))
    locked = {name(line) for line in _requirement_lines()}
    assert top <= locked, f"missing from the lock: {sorted(top - locked)}"


def test_image_installs_the_lock_on_a_pinned_base() -> None:
    dockerfile = (BACKEND_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "requirements.lock.txt" in dockerfile
    base = re.search(r"^FROM\s+(\S+)", dockerfile, re.MULTILINE).group(1)
    # Patch version and Debian release, so Python and ffmpeg can't drift.
    assert re.fullmatch(r"python:\d+\.\d+\.\d+-slim-\w+", base), base


def test_ci_and_local_dev_install_the_same_lock() -> None:
    dev = (BACKEND_DIR / "requirements-dev.txt").read_text(encoding="utf-8")
    assert "-r requirements.lock.txt" in dev
