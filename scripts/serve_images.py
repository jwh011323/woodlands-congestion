"""
Serve data/labeling/images on http://localhost:8081 for Label Studio.

Label Studio loads task images by URL. This tiny server adds the CORS header
the labelling page needs and only listens on localhost.

Usage:
    python scripts/serve_images.py [--port 8081] [--dir data/labeling/images]
"""

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class CORSHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--dir", default="data/labeling/images")
    args = p.parse_args()
    handler = functools.partial(CORSHandler, directory=args.dir)
    print(f"Serving {args.dir} at http://localhost:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
