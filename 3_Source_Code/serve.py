"""Start the website:  python serve.py     (only needs Python; press Ctrl+C to stop)"""
import functools
import http.server
import sys
import webbrowser
from pathlib import Path


class Handler(http.server.SimpleHTTPRequestHandler):
    # Windows can report the wrong type for these, and browsers then refuse to run them.
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm",
                      ".json": "application/json", ".svg": "image/svg+xml"}

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    site = functools.partial(Handler, directory=str(Path(__file__).resolve().parent / "website"))
    # 127.0.0.1 keeps the site private to this computer; browsers allow the camera there without HTTPS.
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), site) as server:
        url = f"http://127.0.0.1:{port}/"
        print("HastaLipi is running at", url)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")
