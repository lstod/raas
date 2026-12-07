"""scripts.fresh_db: recreates the configured database and migrates it; never the `postgres` database."""

from __future__ import annotations

from scripts import fresh_db


def test_recreates_and_migrates_the_configured_database(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(fresh_db.config, "database_url", lambda: "postgresql://u:p@h:5435/raas")
    monkeypatch.setattr(fresh_db.db, "create_database", lambda name, drop, url: calls.append(("create", name, drop)))
    monkeypatch.setattr(fresh_db.db, "migrate", lambda url: calls.append(("migrate", url)) or ["001", "002"])
    assert fresh_db.main([]) == 0
    assert calls == [("create", "raas", True), ("migrate", "postgresql://u:p@h:5435/raas")]
    assert "recreated raas; applied 2" in capsys.readouterr().out


def test_refuses_the_maintenance_database(monkeypatch):
    monkeypatch.setattr(fresh_db.config, "database_url", lambda: "postgresql://u:p@h:5435/postgres")
    monkeypatch.setattr(fresh_db.db, "create_database", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    assert fresh_db.main([]) == 2
