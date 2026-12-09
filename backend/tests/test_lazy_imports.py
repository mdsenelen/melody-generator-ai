"""Guards the OOM fix (see docs/PROGRESS.md).

Importing the app, hitting ``/health``'s status call, and running the whole
transcription path must NOT import ``torch`` -- it costs ~150-250 MB RSS and
on the 512 MiB deploy that is the difference between fitting and being
OOM-killed. Only the generation paths (CVAE / IDDM-PPO) may pull it in.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]


# On macOS, basic_pitch loads its CoreML model through coremltools, which
# imports torch and sklearn itself. Render runs Linux, where coremltools is
# never installed, so these guards are about *our* imports. Blocking
# coremltools makes a Mac run behave like the container instead of failing
# on a dependency prod never loads.
_SIMULATE_LINUX = (
    'import sys; sys.modules["coremltools"] = None\n'
    if sys.platform == "darwin" else ""
)


def _run_isolated(snippet: str) -> None:
    """Run snippet in a fresh interpreter (so sys.modules starts clean)."""
    result = subprocess.run(
        [sys.executable, "-c", _SIMULATE_LINUX + textwrap.dedent(snippet)],
        cwd=BACKEND_DIR,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"stdout:\n{result.stdout}\n\nstderr:\n{result.stderr}"
    )


def test_importing_app_main_does_not_import_torch() -> None:
    _run_isolated(
        """
        import sys
        import app.main  # noqa: F401

        leaked = sorted(m for m in sys.modules if m == "torch" or m.startswith("torch."))
        assert not leaked, f"torch imported just by importing app.main: {leaked}"
        """
    )


def test_transcription_path_does_not_import_music21_or_other_dead_weight() -> None:
    # Phase B import audit (docs/PROGRESS.md "Free-tier hardening"): on the
    # 512 MiB tier every avoidable MB of the idle floor matters. music21 was
    # dropped (key detection now uses _key_from_histogram only); matplotlib /
    # scikit-learn / tensorflow were never pulled and must stay that way.
    _run_isolated(
        """
        import io, sys
        import numpy as np
        import soundfile as sf
        from app import inference

        buf = io.BytesIO()
        sr = 22050
        t = np.linspace(0.0, 1.0, sr, endpoint=False)
        sf.write(buf, (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype("float32"), sr, format="WAV")
        inference.run_basic_pitch(buf.getvalue(), "probe.wav")

        forbidden = ("music21", "matplotlib", "sklearn", "tensorflow", "onnxruntime")
        leaked = sorted(
            m for m in sys.modules
            if any(m == f or m.startswith(f + ".") for f in forbidden)
        )
        assert not leaked, f"transcription path pulled dead-weight imports: {leaked}"
        """
    )


def test_runtime_status_does_not_import_torch() -> None:
    _run_isolated(
        """
        import sys
        from app import inference

        status = inference.get_runtime_status()
        assert status["device"] == "cpu"
        assert "torch" not in sys.modules, "get_runtime_status() imported torch"
        """
    )


def test_transcription_path_does_not_import_torch() -> None:
    _run_isolated(
        """
        import io, sys
        import numpy as np
        import soundfile as sf
        from app import inference

        buf = io.BytesIO()
        sr = 22050
        t = np.linspace(0.0, 1.0, sr, endpoint=False)
        tone = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype("float32")
        sf.write(buf, tone, sr, format="WAV")

        result = inference.run_basic_pitch(buf.getvalue(), "probe.wav")
        assert "note_events" in result

        leaked = sorted(m for m in sys.modules if m == "torch" or m.startswith("torch."))
        assert not leaked, f"the transcription path imported torch: {leaked}"
        """
    )


def test_generation_import_path_still_exposes_torch_backed_names() -> None:
    # The split moved torch-free helpers to app.model.tokens; colab_parity
    # must still re-export them, and importing it (the generation path) does
    # bring in torch -- that's expected and fine.
    _run_isolated(
        """
        import sys
        from app.model.colab_parity import (  # noqa: F401
            MelodyCVAE,
            build_mood_onehot,
            heuristic_mood_from_metrics,
            tokens_to_midi,
        )

        assert "torch" in sys.modules
        """
    )


def test_generation_without_weights_is_503_and_never_imports_torch() -> None:
    # The .pth weights aren't in the image, so a generation request should
    # 503 in ~1ms -- and critically not pay torch's ~150MB import just to
    # fail, since on the 512MB tier that import can OOM a later transcription
    # in the same process.
    _run_isolated(
        """
        import sys
        from fastapi import HTTPException
        from app import inference

        assert not inference.CVAE_WEIGHTS_PATH.exists()  # sanity: no weights here
        try:
            inference._load_cvae_iddm()
        except HTTPException as e:
            assert e.status_code == 503, e.status_code
            assert "missing" in e.detail.lower()
        else:
            raise AssertionError("expected a 503 when weights are absent")

        leaked = sorted(m for m in sys.modules if m == "torch" or m.startswith("torch."))
        assert not leaked, f"weights-missing generation path still imported torch: {leaked}"
        """
    )
