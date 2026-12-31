"""The hosted site's update button. GitHub is faked: nothing here starts a real update."""
import sys
import time
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main  # noqa: F401  (puts the other folders on the path)
from pages import github_update as gu

TOKEN = "secret-token"


class FakeGitHub:
    def __init__(self):
        self.runs, self.started, self.code = [self.run(1)], 0, 200

    @staticmethod
    def run(run_id, status="completed", conclusion="success"):
        return {"id": run_id, "status": status, "conclusion": conclusion, "run_started_at": "2026-12-30T22:49:57Z",
                "updated_at": "2026-12-30T22:50:53Z"}

    def request(self, method, url, headers, timeout, params=None, json=None):
        assert url.startswith("https://api.github.com/repos/") and headers["Authorization"] == f"Bearer {TOKEN}"
        if self.code is None:
            raise requests.ConnectionError(TOKEN)
        response = requests.Response()
        response.status_code = self.code
        if method == "POST":
            assert url.endswith("/update.yml/dispatches") and json == {"ref": "main"}
            self.started += 1
        else:
            response.json = lambda: {"workflow_runs": self.runs[:1]}
        return response


@pytest.fixture
def github(monkeypatch):
    fake = FakeGitHub()
    monkeypatch.setattr(gu.requests, "request", fake.request)
    return fake


def test_the_workflow_exists_and_can_be_started_by_hand():
    path = Path(main.__file__).parent.parent / ".github" / "workflows" / gu.WORKFLOW.rsplit("/", 1)[1]
    assert "workflow_dispatch" in path.read_text(encoding="utf-8")


def test_only_one_update_runs_at_a_time(github, monkeypatch):
    updater = gu.Updater(TOKEN)
    assert not updater.status()["running"]
    assert updater.start() and not updater.start()  # GitHub has not listed the new run yet
    assert updater.status()["running"]
    github.runs.insert(0, github.run(2, "in_progress", None))
    assert updater.status()["running"] and not updater.start() and github.started == 1
    github.runs[0] = github.run(2, conclusion="failure")
    assert updater.status()["ok"] is False
    assert updater.start() and github.started == 2
    now = time.time()
    monkeypatch.setattr(gu.time, "time", lambda: now + gu.APPEARS_WITHIN + 1)
    assert not updater.status()["running"]  # it never appeared, so it can be asked for again


@pytest.mark.parametrize("code, message", [(401, "refused"), (403, "refused"), (500, "error 500"), (None, "could not be reached")])
def test_errors_are_explained_without_the_token(github, code, message):
    github.code = code
    with pytest.raises(gu.UpdateError, match=message) as e:
        gu.Updater(TOKEN).start()
    assert TOKEN not in str(e.value) and github.started == 0
    assert gu.WEB_URL in str(gu.status_view(str(e.value)))


def test_status_view():
    assert "3 min so far" in str(gu.status_view({"running": True, "since": time.time() - 200}))
    assert "finished" in str(gu.status_view({"running": False, "ended": time.time(), "ok": True}))
    assert "failed" in str(gu.status_view({"running": False, "ended": time.time(), "ok": False}))


def test_there_is_a_link_without_a_token(monkeypatch):
    monkeypatch.setattr(gu, "updater", gu.Updater(None))
    assert gu.WEB_URL in str(gu.controls_ui("x"))
    monkeypatch.setattr(gu, "updater", gu.Updater(TOKEN))
    html = str(gu.controls_ui("x"))
    assert 'id="x-start"' in html and TOKEN not in html
