from __future__ import annotations

import os
import socket

from resume_analyzer_web import app

UNSAFE_BROWSER_PORTS = {
    1, 7, 9, 11, 13, 15, 17, 19, 20, 21, 22, 23, 25, 37, 42, 43, 53, 69, 77, 79,
    87, 95, 101, 102, 103, 104, 109, 110, 111, 113, 115, 117, 119, 123, 135, 137,
    139, 143, 161, 179, 389, 427, 465, 512, 513, 514, 515, 526, 530, 531, 532, 540,
    548, 554, 556, 563, 587, 601, 636, 989, 990, 993, 995, 1719, 1720, 1723, 2049,
    3659, 4045, 5060, 5061, 6000, 6566, 6665, 6666, 6667, 6668, 6669, 6697, 10080,
}
PORT_CANDIDATE_RANGES = (
    range(5050, 5060),
    range(5100, 5200),
    range(5200, 5300),
)


def _port_is_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def _pick_browser_safe_port(host: str, preferred_port: int) -> int:
    if preferred_port not in UNSAFE_BROWSER_PORTS and _port_is_available(host, preferred_port):
        return preferred_port

    for candidate_range in PORT_CANDIDATE_RANGES:
        for candidate in candidate_range:
            if candidate in UNSAFE_BROWSER_PORTS:
                continue
            if _port_is_available(host, candidate):
                return candidate

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        fallback_port = sock.getsockname()[1]

    if fallback_port in UNSAFE_BROWSER_PORTS:
        raise RuntimeError("Could not find a browser-safe local port to start the app.")

    return fallback_port


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    requested_port = int(os.getenv("PORT", "5000"))
    port = _pick_browser_safe_port(host, requested_port)
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug, use_reloader=False)
