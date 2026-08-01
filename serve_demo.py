#!/usr/bin/env python3
"""
Simple HTTP server for MiniCPM-o Web UI.
Serves omni_web.html over plain HTTP on localhost.

Usage on server:
  python3 serve_demo.py

On Mac (SSH tunnel):
  ssh -L 28099:localhost:28099 -L 8888:localhost:8888 wxq@<server-ip>

Then open in Mac browser:
  http://localhost:8888/

localhost is treated as a secure context by all browsers,
so microphone access (getUserMedia) works without HTTPS.
"""
import http.server, os, sys

PORT = 8888
HTML_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "omni_web.html")

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            with open(HTML_FILE, "r", encoding="utf-8") as f:
                html = f.read()
            # Patch WS URL to use localhost:28099 (SSH forwarded)
            html = html.replace(
                "ws://localhost:28099/backend",
                "ws://localhost:28099/backend"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        pass  # quiet

print(f"Demo server: http://localhost:{PORT}/")
print(f"HTML: {HTML_FILE}")
print()
print("Mac 上执行 SSH 隧道:")
print(f"  ssh -L 28099:localhost:28099 -L {PORT}:localhost:{PORT} wxq@<server-ip>")
print()
print(f"然后浏览器打开: http://localhost:{PORT}/")
print("(localhost 是安全上下文, 麦克风不需要 HTTPS)")

http.server.HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
