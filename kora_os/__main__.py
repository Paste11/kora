"""Start Kora OS: server plus a desktop window.

The server runs on a background thread and pywebview takes the main
thread, because on Windows the webview must own the main thread. If
pywebview or its renderer is unavailable, the server still comes up and
the URL is printed - Kora being usable in a browser tab beats Kora not
starting.
"""

from __future__ import annotations

import sys
import threading
import time
import webbrowser

from kora_os.api import auth
from kora_os.settings import HOST, PORT, ensure_runtime_directories


def _serve() -> None:
    import uvicorn

    from kora_os.api.server import app

    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


def main() -> int:
    ensure_runtime_directories()

    url = f"http://{HOST}:{PORT}"

    server = threading.Thread(target=_serve, daemon=True)
    server.start()

    # Give uvicorn a moment to bind before pointing a window at it.
    time.sleep(1.5)

    token = auth.load_or_create_token()

    print()
    print("  Kora OS is running.")
    print(f"  Window:      {url}")
    print(f"  Agent token: {token}")
    print()
    print("  Attach an agent with:")
    print(f'    curl -H "Authorization: Bearer {token}" {url}/api/status')
    print()

    if "--no-window" in sys.argv:
        try:
            while server.is_alive():
                time.sleep(1)
        except KeyboardInterrupt:
            pass

        return 0

    try:
        import webview

        webview.create_window(
            "Kora",
            url,
            width=1180,
            height=760,
            background_color="#05080f",
            frameless=False,
        )
        webview.start()
        return 0
    except Exception as error:
        print(f"  Desktop window unavailable ({type(error).__name__}: {error}).")
        print("  Opening in your browser instead.")

        webbrowser.open(url)

        try:
            while server.is_alive():
                time.sleep(1)
        except KeyboardInterrupt:
            pass

        return 0


if __name__ == "__main__":
    raise SystemExit(main())
