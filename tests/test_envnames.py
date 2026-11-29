"""The CHS_ setting names, and the old CLEF_ names that still work."""

from __future__ import annotations

from pathlib import Path

from chs_server import envnames
from chs_server.config import ROOT, Settings, apply_legacy_env
from chs_server.migrate_env import main as migrate


def test_new_names():
    assert envnames.new_name("CLEF_PORT") == "CHS_PORT"
    assert envnames.new_name("CLEF_MESH_HF_TOKEN") == "CHS_MESH_HF_TOKEN"
    assert envnames.new_name("CLEF_QUANTIZATION") == "CHS_CLEF_QUANTIZATION"
    assert envnames.new_name("CLEF_MODEL_ENABLED") == "CHS_CLEF_ENABLED"
    assert envnames.new_name("CHS_PORT") is None


def test_every_clef_field_has_its_alias():
    for field, env in envnames.CLEF_FIELD_ENV.items():
        assert Settings.model_fields[field].validation_alias == env


def test_env_example_uses_only_known_names():
    known = {f.validation_alias or "CHS_" + name.upper() for name, f in Settings.model_fields.items()}
    keys = envnames.read_env_file(ROOT / ".env.example")
    assert keys, ".env.example has no settings"
    unknown = sorted(k for k in keys if k not in known)
    assert not unknown, f".env.example names settings CORE doesn't read: {unknown}"


def test_new_names_are_read(monkeypatch):
    monkeypatch.setenv("CHS_PORT", "9123")
    monkeypatch.setenv("CHS_CLEF_QUANTIZATION", "4bit")
    s = Settings(_env_file=None)
    assert s.port == 9123 and s.quantization == "4bit"
    assert Settings(_env_file=None, quantization="none").quantization == "none"  # field names still work in code


def test_old_names_still_work(monkeypatch, tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text("CLEF_HOST=127.0.0.1\nCHS_PORT=9200\nCLEF_PORT=9999\n", encoding="utf-8")
    environ = {"CLEF_QUANTIZATION": "4bit", "CLEF_WINDOWS_SERVICE": "ClefServer"}
    used = apply_legacy_env(environ, env_file)
    assert used == {"CLEF_QUANTIZATION": "CHS_CLEF_QUANTIZATION", "CLEF_WINDOWS_SERVICE": "CHS_WINDOWS_SERVICE",
                    "CLEF_HOST": "CHS_HOST"}  # CLEF_PORT is ignored: CHS_PORT is already set
    for k, v in environ.items():
        monkeypatch.setenv(k, v)
    s = Settings(_env_file=env_file)
    assert (s.host, s.port, s.quantization) == ("127.0.0.1", 9200, "4bit")


def test_migrate_env_file(tmp_path: Path):
    env_file = tmp_path / ".env"
    original = ("# CORE settings; see CLEF_PORT below\nCLEF_PORT=9000\nexport CLEF_API_KEY=\"a b#c\"\n"
                "CLEF_QUANTIZATION=4bit  # small card\nCHS_HOST=0.0.0.0\nCLEF_HOST=1.2.3.4\nOTHER=1\n")
    env_file.write_text(original, encoding="utf-8")
    assert migrate([str(env_file), "--check"]) == 1
    assert migrate([str(env_file)]) == 0
    text = env_file.read_text(encoding="utf-8")
    assert "CHS_PORT=9000" in text and 'export CHS_API_KEY="a b#c"' in text
    assert "CHS_CLEF_QUANTIZATION=4bit  # small card" in text and "see CHS_PORT below" in text
    assert "# CLEF_HOST=1.2.3.4" in text and "OTHER=1" in text  # duplicate commented out, others untouched
    assert (tmp_path / ".env.clef-backup").read_text(encoding="utf-8") == original
    assert migrate([str(env_file), "--check"]) == 0
