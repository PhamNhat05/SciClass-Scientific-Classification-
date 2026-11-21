"""Chia sẻ web NewsClassifier qua internet bằng Cloudflare Quick Tunnel (miễn phí, không cần tài khoản).

    python share.py                 # chạy web (nếu chưa chạy) và in ra link https://....trycloudflare.com
    python share.py --port 8080

Web vẫn chạy trên máy này; Cloudflare cấp một link công khai trỏ về máy. Link chỉ sống khi
cửa sổ này còn mở và đổi mỗi lần chạy lại. Ai có link đều dùng được web: tắt bằng Ctrl+C khi xong.
Lần đầu, script tải chương trình cloudflared (bản chính thức của Cloudflare trên GitHub) vào thư mục tools/.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import start
from start import ROOT, fail, say

TOOLS_DIR = ROOT / "tools"
RELEASES = "https://github.com/cloudflare/cloudflared/releases/latest/download/"
LINK = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def release_asset() -> str:
    """Tên tệp cloudflared phù hợp với hệ điều hành và kiến trúc máy này."""
    machine = platform.machine().lower()
    arch = "arm64" if machine in {"arm64", "aarch64"} else "amd64" if machine in {"x86_64", "amd64"} else "386"
    if sys.platform == "win32":
        return f"cloudflared-windows-{arch}.exe"
    if sys.platform == "darwin":
        return f"cloudflared-darwin-{'arm64' if arch == 'arm64' else 'amd64'}.tgz"
    return f"cloudflared-linux-{arch}"


def find_cloudflared() -> Path:
    installed = shutil.which("cloudflared")
    if installed:
        return Path(installed)
    target = TOOLS_DIR / ("cloudflared.exe" if sys.platform == "win32" else "cloudflared")
    if target.is_file():
        return target

    asset = release_asset()
    say(f"Chưa có cloudflared. Đang tải bản chính thức: {RELEASES}{asset}")
    TOOLS_DIR.mkdir(exist_ok=True)
    partial = TOOLS_DIR / (asset + ".download")
    try:
        urllib.request.urlretrieve(RELEASES + asset, partial)
    except Exception as exc:
        partial.unlink(missing_ok=True)
        fail(f"Không tải được cloudflared ({exc}). Có thể tự cài theo hướng dẫn tại "
             "https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/ "
             "rồi chạy lại.")
    if asset.endswith(".tgz"):
        with tarfile.open(partial) as archive:
            member = next(item for item in archive.getmembers() if item.name.endswith("cloudflared"))
            with archive.extractfile(member) as source, open(target, "wb") as destination:
                shutil.copyfileobj(source, destination)
        partial.unlink()
    else:
        partial.replace(target)
    if os.name != "nt":
        target.chmod(0o755)
    say(f"Đã tải cloudflared vào {target.relative_to(ROOT)}")
    return target


def copy_to_clipboard(text: str) -> bool:
    commands = {"win32": ["clip"], "darwin": ["pbcopy"]}.get(sys.platform)
    if commands is None:
        commands = ["wl-copy"] if shutil.which("wl-copy") else ["xclip", "-selection", "clipboard"]
    if not shutil.which(commands[0]):
        return False
    try:
        # clip.exe của Windows đọc UTF-16; link chỉ có ký tự ASCII nên mã hóa nào cũng được.
        subprocess.run(commands, input=text.encode("utf-8"), check=True, timeout=5)
        return True
    except Exception:
        return False


def announce(link: str) -> None:
    copied = copy_to_clipboard(link)
    line = "=" * 64
    print(f"\n{line}\n  Link cho người khác dùng thử{' (đã chép vào clipboard)' if copied else ''}:\n"
          f"  {link}\n\n  Chờ 10-30 giây cho Cloudflare kích hoạt rồi hãy mở link.\n"
          f"  Link sống khi cửa sổ này còn mở. Nhấn Ctrl+C để tắt.\n{line}\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chia sẻ web NewsClassifier qua Cloudflare Quick Tunnel.")
    parser.add_argument("--port", type=int, default=8000, help="cổng web (mặc định 8000)")
    args = parser.parse_args()

    cloudflared = find_cloudflared()
    server, port = start.launch(args.port)
    say("Đang mở đường hầm Cloudflare...")
    tunnel = subprocess.Popen(
        [str(cloudflared), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    shown = False
    try:
        for line in tunnel.stdout:
            match = LINK.search(line)
            if match and not shown:
                shown = True
                announce(match.group(0))
            elif " ERR " in line:
                print(line.rstrip(), flush=True)
        if not shown:
            fail("Không mở được đường hầm. Kiểm tra kết nối mạng hoặc tường lửa rồi chạy lại.")
    except KeyboardInterrupt:
        say("Đang tắt link và web...")
    finally:
        start.stop(tunnel)
        start.stop(server)


if __name__ == "__main__":
    main()
