"""The Docker build context must never pick up local-only files.

Render builds from a clean git clone, so this only matters for local
builds of the prod image (docker-compose.parity.yml). Without these
exclusions a local build copied the dev venv (~1 GB), recorded audio from
data/, and .env with real credentials into the image.
"""

from __future__ import annotations

from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]


def _ignored_patterns() -> set[str]:
    text = (BACKEND_DIR / ".dockerignore").read_text(encoding="utf-8")
    return {line.strip() for line in text.splitlines()
            if line.strip() and not line.startswith("#")}


def test_secrets_venvs_and_user_data_are_excluded() -> None:
    patterns = _ignored_patterns()
    for required in (".env", ".env.*", "venv", ".venv", "data"):
        assert required in patterns, f".dockerignore must exclude {required}"


def test_local_weights_are_excluded_so_the_image_fetches_like_prod() -> None:
    # Prod has no .pth in its clone and downloads MODEL_WEIGHTS_URL at boot;
    # baking a local copy in would skip that path.
    assert "app/model/weights/*.pth" in _ignored_patterns()


def test_parity_compose_matches_the_render_free_tier() -> None:
    compose = (BACKEND_DIR / "docker-compose.parity.yml").read_text(encoding="utf-8")
    assert "platform: linux/amd64" in compose
    assert "mem_limit: 512m" in compose
    assert "MODEL_WEIGHTS_URL" in compose
