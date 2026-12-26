"""Starts the web app on this computer only and opens it in the browser."""
import argparse

import shiny

from main import app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FPL Draft web app.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser window.")
    args = parser.parse_args()
    print(f"FPL Draft is at http://127.0.0.1:{args.port}   (Ctrl+C here to stop)")
    shiny.run_app(app, host="127.0.0.1", port=args.port, launch_browser=not args.no_browser,
                  dev_mode=False, log_level="warning")
