#!/usr/bin/env python3
"""
HTTPS + WSS reverse proxy for MiniCPM-o 4.5 full-duplex Web UI.
- Serves omni_web.html over HTTPS (for microphone access)
- Proxies /backend WSS → ws://localhost:28099/backend
Usage: python3 https_proxy.py
Then open: https://<server-ip>:8443/
"""
import asyncio, ssl, os, json, base64, sys
from aiohttp import web, WSMsgType, ClientSession

BACKEND_WS = "ws://localhost:28099/backend"
HTML_FILE  = os.path.join(os.path.dirname(__file__), "omni_web.html")
CERT_DIR   = "/tmp/omni_ssl"
LISTEN_PORT = 8443

def ensure_cert():
    os.makedirs(CERT_DIR, exist_ok=True)
    cert = os.path.join(CERT_DIR, "cert.pem")
    key  = os.path.join(CERT_DIR, "key.pem")
    if not os.path.exists(cert):
        os.system(f'openssl req -x509 -newkey rsa:2048 -nodes -days 3650 '
                  f'-keyout {key} -out {cert} -subj "/CN=mini-cpm-o" 2>/dev/null')
    return cert, key

async def handle_index(request):
    with open(HTML_FILE, "r", encoding="utf-8") as f:
        html = f.read()
    # Patch: use wss:// relative URL
    html = html.replace(
        "ws://localhost:28099/backend",
        "wss://" + request.host + "/backend"
    )
    return web.Response(text=html, content_type="text/html")

async def handle_backend_ws(request):
    """Proxy WSS (browser) → WS (backend)."""
    ws_browser = web.WebSocketResponse(max_msg_size=0)
    await ws_browser.prepare(request)

    async with ClientSession() as session:
        async with session.ws_connect(BACKEND_WS, max_msg_size=0) as ws_backend:
            async def browser_to_backend():
                async for msg in ws_browser:
                    if msg.type == WSMsgType.TEXT:
                        await ws_backend.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await ws_backend.send_bytes(msg.data)
                    elif msg.type == WSMsgType.CLOSE:
                        await ws_backend.close()
                        break

            async def backend_to_browser():
                async for msg in ws_backend:
                    if msg.type == WSMsgType.TEXT:
                        await ws_browser.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await ws_browser.send_bytes(msg.data)
                    elif msg.type == WSMsgType.CLOSE:
                        await ws_browser.close()
                        break

            await asyncio.gather(browser_to_backend(), backend_to_browser())

    return ws_browser

async def main():
    cert, key = ensure_cert()
    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.load_cert_chain(cert, key)

    app = web.Application()
    app.router.add_get("/", handle_index)
    app.router.add_get("/backend", handle_backend_ws)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", LISTEN_PORT, ssl_context=ssl_ctx)

    print(f"HTTPS server: https://0.0.0.0:{LISTEN_PORT}/")
    print(f"Backend proxy: /backend → {BACKEND_WS}")
    print(f"SSL cert: {cert}")
    print(f"\n在 Mac 浏览器打开:")
    # Show likely accessible IPs
    import subprocess
    try:
        ips = subprocess.check_output("hostname -I", shell=True).decode().split()
        for ip in ips:
            if not ip.startswith("172.") and not ip.startswith("169.254"):
                print(f"  https://{ip}:{LISTEN_PORT}/")
    except:
        print(f"  https://<server-ip>:{LISTEN_PORT}/")
    print("\n(自签名证书，浏览器会提示不安全，点'高级'→'继续前往'即可)")

    await site.start()
    # Keep running
    while True:
        await asyncio.sleep(3600)

if __name__ == "__main__":
    asyncio.run(main())
