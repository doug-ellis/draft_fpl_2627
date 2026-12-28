"""Starts the web app: on this computer only, or on the host when FPL_HOSTED is set."""
import argparse
import os
import threading
import webbrowser

import uvicorn

from main import HOSTED, build_gate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FPL Draft web app.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser window.")
    args = parser.parse_args()
    if HOSTED:
        # The host's proxy is the only way in, so its headers (which say the visitor used https) can be trusted.
        uvicorn.run(build_gate(), host="0.0.0.0", port=int(os.environ["PORT"]), forwarded_allow_ips="*")
    else:
        print(f"FPL Draft is at http://127.0.0.1:{args.port}   (Ctrl+C here to stop)")
        if not args.no_browser:
            threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{args.port}"]).start()
        uvicorn.run(build_gate(), host="127.0.0.1", port=args.port, log_level="warning")
