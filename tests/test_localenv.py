"""chs_server.localenv keeps caches and downloads inside the project folder."""

import json
import os
import shutil
from pathlib import Path

import pytest

from chs_server import localenv

REAL = Path(localenv.ROOT)
NAMES = ["TORCH_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH",
         "XDG_CACHE_HOME", "MPLCONFIGDIR", "PIP_CACHE_DIR", "UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "NPM_CONFIG_CACHE",
         "ELECTRON_CACHE", "ELECTRON_BUILDER_CACHE", "TEMP", "TMP", "TMPDIR", "CHS_PROJECT_LOCAL"]


@pytest.fixture()
def root(tmp_path, monkeypatch):
    (tmp_path / "scripts").mkdir()
    shutil.copy(REAL / "scripts" / "localenv.json", tmp_path / "scripts" / "localenv.json")
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def test_runtime_scope_sets_torch_and_triton_under_cache(root, monkeypatch):
    for name in NAMES:
        monkeypatch.setenv(name, "C:/elsewhere") if name != "CHS_PROJECT_LOCAL" else None
    chosen = localenv.apply("runtime", root)
    assert Path(os.environ["TORCH_HOME"]) == root / ".cache" / "torch"
    assert Path(os.environ["TRITON_CACHE_DIR"]).is_dir()
    assert "PIP_CACHE_DIR" not in chosen and os.environ["PIP_CACHE_DIR"] == "C:/elsewhere"   # install scope only
    assert os.environ["TEMP"] == "C:/elsewhere"                                              # temp is for installers


def test_install_scope_adds_pip_and_temp(root):
    localenv.apply("install", root)
    for name in ("PIP_CACHE_DIR", "UV_CACHE_DIR", "NPM_CONFIG_CACHE", "TEMP", "TMP"):
        assert (root / ".cache") in Path(os.environ[name]).parents


def test_opt_out_by_environment(root, monkeypatch):
    monkeypatch.setenv("CHS_PROJECT_LOCAL", "false")
    assert localenv.apply("runtime", root) == {}
    assert "TORCH_HOME" not in os.environ


def test_opt_out_by_env_file(root):
    (root / ".env").write_text("CHS_PORT=1\nCHS_PROJECT_LOCAL=false  # keep the defaults\n", encoding="utf-8")
    assert localenv.enabled(root) is False
    assert localenv.apply("runtime", root) == {}


def test_missing_config_leaves_environment_alone(tmp_path):
    assert localenv.apply("runtime", tmp_path) == {}


def test_every_path_is_relative_and_inside_cache():
    cfg = json.loads((REAL / "scripts" / "localenv.json").read_text(encoding="utf-8"))
    for section in ("runtime", "install"):
        for name, sub in cfg[section].items():
            assert not Path(sub).is_absolute() and ".." not in Path(sub).parts, name
