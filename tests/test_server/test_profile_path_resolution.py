# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3

"""Regression test: dashboard and CLI must resolve the same SLM data dir.

Before the fix, ``server/routes/helpers.py`` and ``server/ui.py`` hardcoded
``MEMORY_DIR = Path.home() / ".superlocalmemory"``. The CLI, via
``SLMConfig.load()`` → ``cli/_lazy_init.py:slm_home()``, honours the
``SLM_DATA_DIR`` / ``SL_MEMORY_PATH`` / ``SLM_HOME`` env vars (and
``config.json:base_dir``). When those diverged, a profile created in the
dashboard landed in ``~/.superlocalmemory/memory.db`` while
``slm profile list`` read a different DB and reported the profile missing.

This test pins the invariant: the server-side path constants must resolve
to the env-overridden directory, not the hard default.
"""

from __future__ import annotations

import importlib
from pathlib import Path


def _reload_helpers():
    """Reload the helpers module so module-level state picks up env vars.

    The path constants are lazy proxies (resolved on first access), but we
    reload to be defensive against any future eager binding.
    """
    import superlocalmemory.server.routes.helpers as helpers
    return importlib.reload(helpers)


def test_memory_dir_respects_slm_data_dir(tmp_path, monkeypatch):
    """MEMORY_DIR must point at $SLM_DATA_DIR, not ~/.superlocalmemory."""
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    helpers = _reload_helpers()
    # Path equality, not string equality: the canonical root is
    # case-normalised, and Windows paths compare case-insensitively.
    assert Path(helpers.MEMORY_DIR) == tmp_path, (
        f"MEMORY_DIR resolved to {helpers.MEMORY_DIR!s}, expected {tmp_path}. "
        "Dashboard profile writes would land in the wrong directory."
    )
    assert Path(helpers.DB_PATH) == tmp_path / "memory.db"
    assert Path(helpers.PROFILES_DIR) == tmp_path / "profiles"


def test_db_path_resolves_under_env_override(tmp_path, monkeypatch):
    """DB_PATH must resolve under the env-overridden home, matching the CLI."""
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    helpers = _reload_helpers()
    # The proxy must behave like a real Path for the operations the route
    # helpers perform: __fspath__ (sqlite3.connect(str(DB_PATH))), /, exists().
    assert Path(os_fspath(helpers.DB_PATH)) == tmp_path / "memory.db"
    derived = helpers.MEMORY_DIR / "profiles.json"
    assert isinstance(derived, Path)
    assert derived == tmp_path / "profiles.json"
    assert helpers.DB_PATH.exists() is False  # nothing created yet


def test_dashboard_and_cli_agree_on_profile_dir(tmp_path, monkeypatch):
    """End-to-end: a profile written via the dashboard path helpers must be
    visible to the CLI read path, because both resolve the same DB."""
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    helpers = _reload_helpers()

    # CLI side: DatabaseManager writes to config.db_path (env-resolved).
    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.storage import schema
    from superlocalmemory.storage.database import DatabaseManager

    config = SLMConfig.load()
    assert Path(config.db_path) == tmp_path / "memory.db", (
        "CLI config.db_path does not match env override — test premise broken"
    )
    db = DatabaseManager(config.db_path)
    db.initialize(schema)
    db.execute(
        "INSERT OR IGNORE INTO profiles (profile_id, name) VALUES (?, ?)",
        ("work", "work"),
    )

    # Dashboard side: route helpers read DB_PATH (must be the same file).
    assert str(helpers.DB_PATH) == str(config.db_path), (
        "Dashboard DB_PATH and CLI config.db_path diverge — profiles created "
        "in the dashboard would be invisible to `slm profile list`."
    )

    # Dashboard read path sees the CLI-written profile.
    merged = helpers.sync_profiles()
    ids = {p["profile_id"] for p in merged}
    assert "work" in ids, f"Dashboard sync_profiles() did not see 'work': {ids}"


def os_fspath(p) -> str:
    import os
    return os.fspath(p)


# ---------------------------------------------------------------------------
# Proxies must behave like real Paths: equality, hashing, never-frozen root
# ---------------------------------------------------------------------------

def test_proxy_equality_and_hash(tmp_path, monkeypatch):
    """DynamicStatePath must compare/hash like the Path it stands for."""
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    import superlocalmemory.server.routes.helpers as helpers
    assert helpers.MEMORY_DIR == tmp_path
    assert helpers.DB_PATH == tmp_path / "memory.db"
    assert hash(helpers.DB_PATH) == hash(tmp_path / "memory.db")
    assert helpers.DB_PATH != tmp_path / "other.db"
    assert len({helpers.DB_PATH, tmp_path / "memory.db"}) == 1


def test_late_env_change_is_visible(tmp_path, monkeypatch):
    """Heads differ from frozen proxies: no cache means a late export
    takes effect on next access (daemons fix env at startup regardless)."""
    first, second = tmp_path / "first", tmp_path / "second"
    monkeypatch.setenv("SLM_DATA_DIR", str(first))
    import superlocalmemory.server.routes.helpers as helpers
    assert str(helpers.MEMORY_DIR) == str(first)
    monkeypatch.setenv("SLM_DATA_DIR", str(second))
    assert str(helpers.MEMORY_DIR) == str(second)


def test_legacy_aliases_still_honoured(tmp_path, monkeypatch):
    """SL_MEMORY_PATH / SLM_HOME keep working through the CLI precedence."""
    for var in ("SL_MEMORY_PATH", "SLM_HOME"):
        monkeypatch.delenv("SLM_DATA_DIR", raising=False)
        monkeypatch.delenv("SL_MEMORY_PATH", raising=False)
        monkeypatch.delenv("SLM_HOME", raising=False)
        monkeypatch.setenv(var, str(tmp_path))
        import superlocalmemory.server.routes.helpers as helpers
        assert str(helpers.MEMORY_DIR) == str(tmp_path), var


def test_env_beats_stale_home_config(tmp_path, monkeypatch):
    """Env override wins even when the default config names a base_dir."""
    import json
    from unittest.mock import patch
    fake_home = tmp_path / "home"
    (fake_home / ".superlocalmemory").mkdir(parents=True)
    (fake_home / ".superlocalmemory" / "config.json").write_text(
        json.dumps({"base_dir": str(tmp_path / "stale")}))
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path / "live"))
    with patch("pathlib.Path.home", return_value=fake_home):
        import superlocalmemory.server.routes.helpers as helpers
        assert str(helpers.MEMORY_DIR) == str(tmp_path / "live")
