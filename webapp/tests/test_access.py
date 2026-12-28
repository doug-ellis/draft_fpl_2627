import sys
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import access
import main

PASSWORD = "correct-horse-battery"


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.setattr(access, "WRONG_PASSWORD_WAIT", 0)
    return access.Gate(main.public_app, main.private_app, PASSWORD)


def private_pages_in(html):
    return [page.id for page in main.PAGES if f'data-value="{page.id}"' in html]


def test_visitors_get_only_the_league_page(gate):
    html = TestClient(gate).get("/").text
    assert 'data-value="league"' in html and private_pages_in(html) == []


def test_login_and_logout(gate):
    client = TestClient(gate)
    assert client.post("/login", data={"password": "wrong"}).status_code == 401
    assert private_pages_in(client.get("/").text) == []
    assert private_pages_in(client.post("/login", data={"password": PASSWORD}).text) == [p.id for p in main.PRIVATE_PAGES]
    assert private_pages_in(client.get("/logout").text) == []


@pytest.mark.parametrize("make", [
    lambda gate: "x", lambda gate: ".", lambda gate: f"{int(time.time()) + 999}.bad",
    lambda gate: gate.make_cookie(now=time.time() - access.MAX_AGE - 1),
    lambda gate: access.Gate(None, None, "another-password").make_cookie()])
def test_bad_cookies_are_refused(gate, make):
    html = TestClient(gate, cookies={access.COOKIE: make(gate)}).get("/").text
    assert private_pages_in(html) == []


@pytest.mark.parametrize("logged_in", [False, True])
def test_websocket_goes_to_the_same_app_as_the_page(logged_in):
    reached = []

    def fake(name):
        async def app(scope, receive, send):
            reached.append(name)
            await receive()
            await send({"type": "websocket.close"})
        return app
    gate = access.Gate(fake("public"), fake("private"), PASSWORD)
    client = TestClient(gate, cookies={access.COOKIE: gate.make_cookie()} if logged_in else {})
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/websocket/"):
        pass
    assert reached == ["private" if logged_in else "public"]


def test_the_browser_never_reuses_an_old_page(gate):
    assert TestClient(gate).get("/").headers["cache-control"] == "no-store"


def test_password_is_required(monkeypatch):
    monkeypatch.delenv("FPL_APP_PASSWORD", raising=False)
    with pytest.raises(SystemExit):
        access.read_password()
