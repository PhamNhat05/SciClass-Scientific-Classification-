"""Chạy web NewsClassifier trên máy.

    python start.py                 # chạy web tại http://127.0.0.1:8000 và mở trình duyệt
    python start.py --port 8080     # đổi cổng
    python start.py --lan           # cho máy khác trong cùng mạng Wi-Fi/LAN truy cập
    python start.py --no-browser    # không tự mở trình duyệt

Lần đầu, script tạo môi trường ảo .venv ở thư mục dự án và cài thư viện
(Web/requirements.txt và requirements.txt của gói mô hình — đúng phiên bản đã huấn luyện mô hình).
Những lần sau chỉ cài lại khi các tệp requirements thay đổi. Dừng web bằng Ctrl+C.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "Web"
VENV_DIR = ROOT / ".venv"
# Thư viện của web và của gói mô hình (gói ghép sciclass nếu có, nếu không thì gói tin báo cũ).
MODEL_REQUIREMENTS = [ROOT / "Model" / "artifacts" / name / "requirements.txt" for name in ("sciclass", "news")]
REQUIREMENTS = [WEB_DIR / "requirements.txt",
                next((path for path in MODEL_REQUIREMENTS if path.is_file()), MODEL_REQUIREMENTS[-1])]
STAMP = VENV_DIR / "newsclassifier-requirements.txt"
MIN_PYTHON = (3, 11)


def say(message: str) -> None:
    print(f"[NewsClassifier] {message}", flush=True)


def fail(message: str) -> None:
    say(f"LỖI: {message}")
    # Khi bấm đúp tệp .py trên Windows, cửa sổ đóng ngay lúc script kết thúc: giữ lại để đọc lỗi.
    if os.name == "nt" and sys.stdin and sys.stdin.isatty():
        input("Nhấn Enter để đóng cửa sổ...")
    sys.exit(1)


def venv_python() -> Path:
    return VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def requirements_signature() -> str:
    digest = hashlib.sha256()
    for path in REQUIREMENTS:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def ensure_environment() -> Path:
    """Tạo .venv và cài thư viện nếu cần; trả về đường dẫn python trong .venv."""
    if sys.version_info < MIN_PYTHON:
        fail(f"Cần Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} trở lên (đang dùng {sys.version.split()[0]}). "
             "Tải tại https://www.python.org/downloads/")
    missing = [str(path.relative_to(ROOT)) for path in REQUIREMENTS if not path.is_file()]
    if missing:
        fail("Thiếu tệp " + ", ".join(missing) + ". Hãy tải đầy đủ mã nguồn của dự án.")

    python = venv_python()
    if not python.is_file():
        say(f"Tạo môi trường Python tại {VENV_DIR.name}/ (chỉ làm lần đầu)...")
        venv.EnvBuilder(with_pip=True).create(VENV_DIR)
    signature = requirements_signature()
    if not STAMP.is_file() or STAMP.read_text(encoding="utf-8").strip() != signature:
        say("Cài thư viện (lần đầu mất vài phút)...")
        command = [str(python), "-m", "pip", "install", "--disable-pip-version-check"]
        for path in REQUIREMENTS:
            command += ["-r", str(path)]
        if subprocess.call(command) != 0:
            fail("Cài thư viện không thành công. Xem thông báo của pip ở trên.")
        STAMP.write_text(signature, encoding="utf-8")
    return python


def health(port: int) -> dict | None:
    """Thông tin /api/health nếu NewsClassifier đang chạy ở cổng này, ngược lại None."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as response:
            data = json.load(response)
        return data if isinstance(data, dict) and "model_status" in data else None
    except Exception:
        return None


def port_is_free(port: int, host: str) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name != "nt":
            # Giống uvicorn: cổng vừa được web trước đó dùng (trạng thái TIME_WAIT) vẫn dùng lại được.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
            return True
        except OSError:
            return False


def free_port(start: int, host: str) -> int:
    for port in range(start, start + 50):
        if port_is_free(port, host):
            return port
    fail(f"Không tìm được cổng trống từ {start} đến {start + 49}.")


def start_server(python: Path, port: int, host: str) -> subprocess.Popen:
    command = [str(python), "-m", "uvicorn", "backend.main:app", "--host", host, "--port", str(port)]
    return subprocess.Popen(command, cwd=WEB_DIR)


def wait_until_ready(process: subprocess.Popen, port: int, timeout: float = 180) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            fail("Web dừng ngay khi khởi động. Xem lỗi ở trên.")
        info = health(port)
        if info:
            return info
        time.sleep(0.5)
    fail(f"Web chưa sẵn sàng sau {int(timeout)} giây.")


def lan_addresses() -> list[str]:
    addresses = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))  # không gửi gói tin; chỉ để biết địa chỉ của card mạng chính
            addresses.add(probe.getsockname()[0])
    except OSError:
        pass
    return sorted(address for address in addresses if not address.startswith("127."))


def launch(port: int = 8000, lan: bool = False) -> tuple[subprocess.Popen | None, int]:
    """Bảo đảm web đang chạy; trả về (tiến trình do script bật hoặc None nếu web đã chạy sẵn, cổng)."""
    host = "0.0.0.0" if lan else "127.0.0.1"
    if health(port):
        say(f"Web đã chạy sẵn tại http://127.0.0.1:{port}")
        return None, port
    python = ensure_environment()
    if not port_is_free(port, host):
        new_port = free_port(port + 1, host)
        say(f"Cổng {port} đang bận, dùng cổng {new_port}.")
        port = new_port
    say(f"Khởi động web ở cổng {port}...")
    process = start_server(python, port, host)
    info = wait_until_ready(process, port)
    status = {"ready": "Mô hình đã sẵn sàng", "missing": "CHƯA CÓ GÓI MÔ HÌNH (Model/artifacts/sciclass)",
              "load_error": "KHÔNG NẠP ĐƯỢC MÔ HÌNH, xem lỗi ở trên"}.get(info.get("model_status"), "?")
    say(f"Web đang chạy tại http://127.0.0.1:{port} · {status}")
    kind = {"sciclass": "mô hình ghép SciClass (5 nhóm, bài nghiên cứu → 6 lĩnh vực)",
            "news": "mô hình tin báo 4 nhóm cũ (chưa có Model/artifacts/sciclass)"}.get(info.get("model_kind"))
    if kind:
        say(f"Đang dùng {kind}")
    if info.get("paper_model_status") == "load_error":
        say("KHÔNG NẠP ĐƯỢC gói Model/artifacts/sciclass, xem lỗi ở trên")
    if lan:
        for address in lan_addresses():
            say(f"Máy khác cùng mạng mở: http://{address}:{port}")
    return process, port


def stop(process: subprocess.Popen | None) -> None:
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy web NewsClassifier trên máy.")
    parser.add_argument("--port", type=int, default=8000, help="cổng web (mặc định 8000)")
    parser.add_argument("--lan", action="store_true", help="cho máy khác cùng mạng truy cập")
    parser.add_argument("--no-browser", action="store_true", help="không tự mở trình duyệt")
    args = parser.parse_args()

    process, port = launch(args.port, args.lan)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [f"http://127.0.0.1:{port}"]).start()
    if process is None:
        return
    say("Nhấn Ctrl+C để dừng web.")
    try:
        process.wait()
    except KeyboardInterrupt:
        say("Đang dừng web...")
    finally:
        stop(process)


if __name__ == "__main__":
    main()
