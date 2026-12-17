"""Once the system is frozen, any change to code, semantic layer or requirements fails this test."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "freeze_system", Path(__file__).resolve().parents[1] / "scripts" / "freeze_system.py")
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)


def test_fingerprint_covers_code_and_rules():
    files = fs.fingerprint()
    assert "aianalyst/pipeline/verifier.py" in files
    assert "config/semantic_retail.yaml" in files and "requirements.txt" in files


def test_line_endings_do_not_change_the_fingerprint(tmp_path, monkeypatch):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_bytes(b"x = 1\r\ny = 2\r\n")
    b.write_bytes(b"x = 1\ny = 2\n")
    monkeypatch.setattr(fs, "ROOT", tmp_path)
    monkeypatch.setattr(fs, "system_files", lambda: [a, b])
    h = fs.fingerprint()
    assert h["a.py"] == h["b.py"]


def test_system_unchanged_since_freeze():
    if not fs.FREEZE.exists():
        pytest.skip("system not frozen yet")
    assert fs.check() == []
