"""The password lock: visitors get the public app, and whoever has logged in gets the full one."""
import asyncio
import hashlib
import hmac
import html
import os
import time

from starlette.requests import HTTPConnection, Request
from starlette.responses import HTMLResponse, RedirectResponse

COOKIE = "fpl_login"
MAX_AGE = 60 * 24 * 3600  # seconds a login lasts
MIN_LENGTH = 12
WRONG_PASSWORD_WAIT = 1.0

FORM = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Log in</title>
<meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="font-family: system-ui; max-width: 20rem; margin: 4rem auto; padding: 0 1rem">
<h1 style="font-size: 1.4rem">Log in</h1><p role="alert">{message}</p>
<form method="post" action="/login"><label for="password">Password</label>
<input id="password" name="password" type="password" autocomplete="current-password" required autofocus
 style="display: block; width: 100%; box-sizing: border-box; font-size: 1rem; padding: .5rem; margin: .4rem 0 1rem">
<button style="font-size: 1rem; padding: .5rem 1rem">Log in</button></form>
<p><a href="/">Back to the league page</a></p></body></html>"""


def read_password():
    password = os.environ.get("FPL_APP_PASSWORD", "")
    if len(password) < MIN_LENGTH:
        raise SystemExit(f"Set FPL_APP_PASSWORD to a password of at least {MIN_LENGTH} characters. See webapp/README.md.")
    return password


class Gate:
    """An ASGI app that passes each request to public_app or private_app. Anything unclear goes to public_app."""

    def __init__(self, public_app, private_app, password):
        self.public_app, self.private_app = public_app, private_app
        self.password = password
        # Changing the password logs everyone out.
        self.key = hashlib.scrypt(password.encode(), salt=b"fpl-draft-login", n=2**14, r=8, p=1)
        self.turn = asyncio.Lock()

    def make_cookie(self, now=None):
        expires = str(int((now or time.time()) + MAX_AGE))
        return f"{expires}.{self._sign(expires)}"

    def _sign(self, text):
        return hmac.new(self.key, text.encode(), hashlib.sha256).hexdigest()

    def is_logged_in(self, scope):
        expires, _, signature = HTTPConnection(scope).cookies.get(COOKIE, "").partition(".")
        if not hmac.compare_digest(signature.encode(), self._sign(expires).encode()):
            return False
        return int(expires) > time.time()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.public_app(scope, receive, send)
        if scope["type"] == "http" and scope["path"] in ("/login", "/logout"):
            response = await self.answer(Request(scope, receive))
            return await response(scope, receive, send)
        app = self.private_app if self.is_logged_in(scope) else self.public_app
        if scope["type"] == "http" and scope["path"] == "/":
            send = self._no_store(send)
        await app(scope, receive, send)

    @staticmethod
    def _no_store(send):
        """Both apps share one address, so the browser must not show one's page in place of the other's."""
        async def wrapped(message):
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message["headers"] if k.lower() != b"cache-control"]
                message = {**message, "headers": [*headers, (b"cache-control", b"no-store")]}
            await send(message)
        return wrapped

    async def answer(self, request):
        secure = request.url.scheme == "https"
        if request.url.path == "/logout":
            response = RedirectResponse("/", status_code=303)
            response.delete_cookie(COOKIE, httponly=True, samesite="lax", secure=secure)
            return response
        if request.method != "POST":
            return self._form("")
        form = await request.form(max_files=0, max_fields=5)
        given = str(form.get("password", ""))
        async with self.turn:  # one guess at a time, however many arrive together
            if not hmac.compare_digest(given.encode(), self.password.encode()):
                await asyncio.sleep(WRONG_PASSWORD_WAIT)
                return self._form("Wrong password.", 401)
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(COOKIE, self.make_cookie(), max_age=MAX_AGE, httponly=True, samesite="lax", secure=secure)
        return response

    @staticmethod
    def _form(message, status=200):
        return HTMLResponse(FORM.format(message=html.escape(message)), status, headers={"Cache-Control": "no-store"})
