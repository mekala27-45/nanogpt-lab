"""Exercise the standalone reader in an isolated Chrome session on a hosted CI runner."""

from contextlib import contextmanager
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import requests

from build import build


def until(condition, reason):
    deadline = time.monotonic() + 18
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.1)
    raise AssertionError(reason)


@contextmanager
def chrome():
    # Use the local WebDriver shipped on GitHub's Linux image. No downloaded browser packages.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    root = f"http://127.0.0.1:{port}"
    with requests.Session() as http:
        http.trust_env = False
        driver = subprocess.Popen([shutil.which("chromedriver"), f"--port={port}"])
        session = None
        try:
            def ready():
                try:
                    return http.get(root + "/status", timeout=1).ok
                except requests.ConnectionError:
                    return False

            until(ready, "ChromeDriver did not start")
            caps = {"browserName": "chrome", "goog:chromeOptions": {
                "args": ["--headless=new", "--disable-background-networking", "--no-first-run"]
            }}
            response = http.post(root + "/session", json={"capabilities": {"alwaysMatch": caps}},
                                 timeout=40).json()["value"]
            if "sessionId" not in response:
                raise RuntimeError(response.get("message", "Could not open a test browser"))
            session = root + "/session/" + response["sessionId"]

            def post(route, **request):
                result = http.post(session + "/" + route, json=request, timeout=15)
                value = result.json()["value"]
                if not result.ok:
                    raise AssertionError(str(value)[:450])
                return value

            yield post
        finally:
            if session:
                http.delete(session, timeout=10)
            driver.terminate()
            driver.wait(timeout=10)


def exercise(page):
    with chrome() as post:
        def js(source):
            return post("execute/sync", script="const get=id=>document.getElementById(id);" + source, args=[])

        for width in [1366, 390]:
            post("window/rect", width=width, height=872)
            post("url", url=page.as_uri())
            until(lambda: js("return !get('measure').disabled || !!get('error').textContent"),
                  "Worker did not respond")
            assert not js("return get('error').textContent"), js("return get('error').textContent")
            actual = js("return innerWidth")
            assert (actual <= 680) == (width <= 680), actual
            assert js("return document.documentElement.scrollWidth <= innerWidth + 1")
            assert js("return get('summary').textContent.includes('40 characters in 16 rounds')")
            assert js("return get('glyphs').querySelector('.reject') !== null")
            js("get('toggle').click()")
            assert js("return get('probs').hidden && !!document.querySelector('.pending')")
            # Send real key events to the active browser element. A synthetic event dispatched
            # directly on Document has no Element.closest and cannot model a user's keypress.
            post("actions", actions=[{"type": "key", "id": "keyboard", "actions": [
                {"type": "keyDown", "value": " "}, {"type": "keyUp", "value": " "}
            ]}])
            assert js("return !get('probs').hidden && !!document.querySelector('.edit')")
            js("get('glyphs').querySelector('button').click()")
            assert js("return get('annotation').textContent === 'Kept in ink'")
            js("get('restart').click(); get('next').click()")
            assert js("return get('scrub').value === '2'")
            js("get('temperature').value='0'; get('run').click()")
            until(lambda: js("return !get('run').disabled"), "Greedy worker stalled")
            js("get('measure').click()")
            until(lambda: js("return !get('numbers').hidden"), "Timing stalled")
            assert js("return get('parity').textContent.includes('identical')")
            assert js("return get('bench').scrollWidth <= get('bench').clientWidth + 1")
            js("get('close').click();get('prompt').value='123';get('run').click()")
            until(lambda: js("return !!get('error').textContent"), "Unsupported prompt went unnoticed")
            assert js("return get('summary').textContent.includes('40 characters in 11 rounds')")
            assert not js("return performance.getEntriesByType('resource').some(e=>e.name.startsWith('http'))")
            print("Proof reader passed at", actual, "CSS pixels")


if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve()
    build(dest)
    exercise(dest)
