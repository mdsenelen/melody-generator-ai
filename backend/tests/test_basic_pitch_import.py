"""Basic Pitch must fail loudly, not quietly.

The import at the top of inference.py used to swallow every exception and
leave basic_pitch_predict = None. Transcription then fell back to pyin on the
first 60 s with no error anywhere. That happened for real: setuptools >= 81
dropped pkg_resources, which resampy (a basic_pitch dependency) imports, so
every local venv transcribed with pyin while prod used Basic Pitch.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app import inference  # noqa: E402


def test_basic_pitch_imports_in_this_environment() -> None:
    # Guards the dependency set itself (requirements.txt pins setuptools<81).
    assert inference.basic_pitch_predict is not None, (
        "Basic Pitch failed to import, so transcription would silently use "
        f"pyin: {inference.BASIC_PITCH_IMPORT_ERROR}"
    )
    assert inference.BASIC_PITCH_IMPORT_ERROR is None


def test_failed_import_is_logged_at_error_and_returned(monkeypatch, caplog) -> None:
    # A None entry in sys.modules makes `import basic_pitch.inference` raise.
    monkeypatch.setitem(sys.modules, "basic_pitch.inference", None)

    with caplog.at_level(logging.ERROR, logger=inference.logger.name):
        model_path, model_cls, predict, error = inference._import_basic_pitch()

    assert (model_path, model_cls, predict) == (None, None, None)
    assert error is not None and "basic_pitch.inference" in error
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors, "a failed Basic Pitch import must log at ERROR"
    assert "pyin" in errors[0].getMessage()


def test_successful_import_returns_no_error() -> None:
    model_path, model_cls, predict, error = inference._import_basic_pitch()
    assert error is None
    assert model_path is not None and model_cls is not None and predict is not None


def test_runtime_status_reports_the_import_error(monkeypatch) -> None:
    monkeypatch.setattr(inference, "basic_pitch_predict", None)
    monkeypatch.setattr(inference, "ICASSP_2022_MODEL_PATH", None)
    monkeypatch.setattr(
        inference, "BASIC_PITCH_IMPORT_ERROR",
        "ModuleNotFoundError: No module named 'pkg_resources'")

    status = inference.get_runtime_status()

    assert status["basic_pitch_available"] is False
    assert status["basic_pitch_model"] is None
    assert "pkg_resources" in status["basic_pitch_import_error"]


def test_runtime_status_names_the_model_file_in_use() -> None:
    # Different platforms load different model files (CoreML on macOS,
    # TFLite/ONNX on Linux), which transcribe slightly differently.
    status = inference.get_runtime_status()

    assert status["basic_pitch_model"] == os.path.basename(
        str(inference.ICASSP_2022_MODEL_PATH))
    assert status["basic_pitch_import_error"] is None
