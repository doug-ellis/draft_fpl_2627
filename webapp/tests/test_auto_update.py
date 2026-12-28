import json
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import auto_update
import league_data as ld


def fail():
    raise requests.ConnectionError


def make_raw(finished):
    return {"game": {"next_event": 21}, "fixtures": [{"event": 20, "finished": finished, "finished_provisional": True}]}


@pytest.fixture
def output(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))
    return tmp_path / "out"


def test_nothing_happens_until_bonus_points_are_in(output, monkeypatch):
    monkeypatch.setattr(ld, "fetch_all", lambda: make_raw(finished=False))
    monkeypatch.setattr(auto_update.subprocess, "run", lambda *a, **k: pytest.fail("ran something"))
    auto_update.main()
    assert "updated=false" in output.read_text()


def test_incomplete_results_stop_the_update(output, monkeypatch):
    monkeypatch.setattr(ld, "fetch_all", lambda: make_raw(finished=True))
    monkeypatch.setattr(auto_update, "unscraped", lambda *a: {20: ["not scraped"]})
    monkeypatch.setattr(auto_update, "scrape", lambda *a: None)
    with pytest.raises(SystemExit, match="incomplete"):
        auto_update.main()
    assert not output.exists()  # so the workflow neither commits nor deploys


def test_snapshot_is_used_only_when_there_is_nothing_newer(tmp_path):
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps({"fetched_at": 123.0, "raw": {"from": "snapshot"}}))
    live = ld.LiveData(fetch=fail, snapshot=path)
    assert live.get() == {"from": "snapshot"} and live.fetched_at == 123.0 and live.error
    live._fetch = lambda: {"from": "site"}
    assert live.get() == {"from": "site"} and live.error is None
    live._fetch = fail
    assert live.get(force=True) == {"from": "site"}
    with pytest.raises(ld.DataError):
        ld.LiveData(fetch=fail, snapshot=tmp_path / "missing.json").get()
