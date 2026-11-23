"""Extract text from supported files and public news URLs."""

import http.client
import ipaddress
import re
import socket
import ssl
import zlib
from http.cookies import CookieError, SimpleCookie
from io import BytesIO
from pathlib import Path
from urllib.parse import quote, urldefrag, urljoin, urlsplit
from zipfile import ZipFile

from .settings import LIMITS


class ArticleError(ValueError):
    pass


def public_addresses(host: str, port: int) -> list[str]:
    addresses = list(dict.fromkeys(
        info[4][0] for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ))
    if not addresses or any(
        not ipaddress.ip_address(address).is_global or ipaddress.ip_address(address).is_multicast
        for address in addresses
    ):
        raise ArticleError("URL phải trỏ đến máy chủ công khai.")
    return sorted(addresses, key=lambda address: ipaddress.ip_address(address).version)


HTML_TYPES = {"text/html", "application/xhtml+xml"}
HTML_TAGS = re.compile(
    r"</?(?:html|head|body|article|main|section|div|p|br|h[1-6]|span|a|li|ul|ol|figure|strong|em|b|i)\b[^>]*>",
    re.IGNORECASE,
)


def decompress(raw: bytes, encoding: str, limit: int) -> bytes:
    """Giải nén gzip/deflate (nhiều trang báo luôn nén), có chặn dung lượng sau giải nén."""
    if len(raw) > limit:
        raise ArticleError("Trang nguồn vượt giới hạn dung lượng.")
    encoding = (encoding or "identity").strip().lower()
    if encoding in {"", "identity"}:
        return raw
    if encoding in {"gzip", "x-gzip"}:
        modes = [zlib.MAX_WBITS | 16]
    elif encoding == "deflate":
        modes = [zlib.MAX_WBITS, -zlib.MAX_WBITS]
    else:
        raise ArticleError(f"Trang nguồn dùng kiểu nén {encoding} chưa được hỗ trợ. "
                           "Hãy dán nội dung hoặc tải tệp.")
    for wbits in modes:
        try:
            inflater = zlib.decompressobj(wbits)
            body = inflater.decompress(raw, limit + 1)
        except zlib.error:
            continue
        if len(body) > limit or inflater.unconsumed_tail:
            raise ArticleError("Trang nguồn vượt giới hạn dung lượng.")
        return body
    raise ArticleError("Không giải nén được trang nguồn.")


def looks_like_page(body: bytes) -> bool:
    head = body[:4096].decode("utf-8", "ignore").lstrip().lower()
    return head.startswith(("<!doctype html", "<html")) or "<body" in head


def looks_like_html(text: str) -> bool:
    """Văn bản dán vào có phải mã HTML không (cần ít nhất vài thẻ thường gặp)."""
    return len(HTML_TAGS.findall(text[:200_000])) >= 3


class CookieJar:
    """Giữ cookie giữa các lần chuyển hướng như trình duyệt.

    Nhiều trang báo đặt cookie ở lần truy cập đầu rồi chuyển hướng về chính URL đó; nếu không gửi lại
    cookie, trang sẽ chuyển hướng mãi. Chỉ dùng trong một lần tải bài, không lưu lại sau đó."""

    def __init__(self):
        self.cookies = {}  # (domain, name) -> (value, host_only, secure)

    def update(self, host: str, headers: list[str]) -> None:
        for header in headers:
            jar = SimpleCookie()
            try:
                jar.load(header)
            except CookieError:
                continue
            for name, morsel in jar.items():
                domain = (morsel["domain"] or "").lstrip(".").lower()
                if domain and not (host == domain or host.endswith("." + domain)):
                    continue  # không nhận cookie cho tên miền khác
                key = (domain or host, name)
                if morsel["max-age"] == "0" or not morsel.value:
                    self.cookies.pop(key, None)
                else:
                    self.cookies[key] = (morsel.value, not domain, bool(morsel["secure"]))

    def header(self, host: str, secure: bool) -> str:
        pairs = []
        for (domain, name), (value, host_only, needs_tls) in sorted(self.cookies.items()):
            matches = host == domain if host_only else host == domain or host.endswith("." + domain)
            if matches and (secure or not needs_tls):
                pairs.append(f"{name}={value}")
        return "; ".join(pairs)


def fetch_html(url: str) -> tuple[bytes, str]:
    timeout = LIMITS["fetch_timeout_seconds"]
    cookies = CookieJar()
    visited = set()
    url = urldefrag(url)[0]
    for _ in range(LIMITS["max_redirects"] + 1):
        if len(url) > 2048 or any(ch.isspace() or ord(ch) < 32 or ch == "\\" for ch in url):
            raise ArticleError("URL không hợp lệ.")
        try:
            parts = urlsplit(url)
            host = parts.hostname
            if parts.scheme not in {"http", "https"} or not host or parts.username is not None:
                raise ArticleError("Chỉ hỗ trợ URL HTTP hoặc HTTPS công khai.")
            host = host.encode("idna").decode("ascii")
            secure = parts.scheme == "https"
            port = 443 if secure else 80
            if parts.port not in {None, port}:
                raise ArticleError("URL phải dùng cổng HTTP hoặc HTTPS mặc định.")
            addresses = public_addresses(host, port)
        except ArticleError:
            raise
        except (ValueError, UnicodeError, OSError) as exc:
            raise ArticleError("Không tìm được máy chủ của URL.") from exc

        path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
        if parts.query:
            path += "?" + quote(parts.query, safe="/?%:@!$&'()*+,;=-._~")
        # Connect to the checked address. Keep the original host for Host and TLS.
        connection = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            connection.sock = socket.create_connection((addresses[0], port), timeout=timeout)
            if secure:
                connection.sock = ssl.create_default_context().wrap_socket(
                    connection.sock, server_hostname=host
                )
            cookie = cookies.header(host, secure)
            state = (url, cookie)
            if state in visited:
                raise ArticleError("Trang nguồn chuyển hướng vòng lặp, thường do trang chặn truy cập tự động "
                                   "hoặc cần chạy JavaScript. Hãy dán nội dung bài hoặc tải tệp.")
            visited.add(state)
            headers = {
                "User-Agent": "Mozilla/5.0 (compatible; NewsClassifier/1.0)",
                "Accept": "text/html, application/xhtml+xml;q=0.9, */*;q=0.5",
                "Accept-Language": "vi, en;q=0.7",
                "Accept-Encoding": "gzip, deflate",
                "Connection": "close",
            }
            if cookie:
                headers["Cookie"] = cookie
            connection.request("GET", path, headers=headers)
            with connection.getresponse() as response:
                cookies.update(host, response.headers.get_all("Set-Cookie") or [])
                if response.status in {301, 302, 303, 307, 308}:
                    location = response.getheader("Location")
                    if not location:
                        raise ArticleError("Máy chủ chuyển hướng thiếu địa chỉ đích.")
                    url = urldefrag(urljoin(url, location.strip()))[0]
                    continue
                if response.status in {401, 403, 429, 503}:
                    raise ArticleError(f"{host.removeprefix('www.')} từ chối công cụ tải bài tự động "
                                       f"(HTTP {response.status}). Hãy mở bài trên trình duyệt rồi bấm nút "
                                       "“Gửi sang NewsClassifier” trên thanh dấu trang, hoặc dán nội dung bài.")
                if response.status != 200:
                    raise ArticleError(f"Nguồn báo trả về HTTP {response.status}. "
                                       "Hãy dán nội dung hoặc tải tệp.")
                limit = LIMITS["max_fetch_bytes"]
                body = decompress(response.read(limit + 1),
                                  response.getheader("Content-Encoding", "identity"), limit)
                mime = response.headers.get_content_type()
                if mime not in HTML_TYPES and not looks_like_page(body):
                    raise ArticleError(f"URL trả về nội dung {mime}, không phải trang báo HTML. "
                                       "Hãy dán nội dung hoặc tải tệp.")
                return body, url
        except (OSError, http.client.HTTPException) as exc:
            raise ArticleError("Không thể tải trang nguồn hoặc máy chủ phản hồi quá chậm.") from exc
        finally:
            connection.close()
    raise ArticleError(f"URL chuyển hướng quá {LIMITS['max_redirects']} lần. Hãy mở bài trên trình duyệt, "
                       "dán địa chỉ cuối cùng hiện trên thanh địa chỉ, hoặc dán nội dung bài.")


def extract_article(html: bytes | str, url: str | None = None) -> dict:
    """Bóc tiêu đề, mô tả và thân bài từ mã HTML."""
    from trafilatura import bare_extraction, html2txt

    article = bare_extraction(
        html, url=url, include_comments=False, include_tables=False, favor_precision=True,
        with_metadata=True,  # trafilatura 2.x chỉ lấy tiêu đề và mô tả khi bật tùy chọn này
    )
    content = (article.text or "") if article else ""
    if len(content.strip()) < 100:
        # Đoạn HTML ngắn (chỉ vài thẻ <p>) có thể bị bỏ qua: lấy toàn bộ chữ trong trang.
        content = html2txt(html) or ""
    if len(content.strip()) < 100:
        raise ArticleError("Không trích xuất được bài đủ dài. Hãy dán nội dung hoặc tải tệp.")
    return {"title": (article.title if article else "") or "",
            "description": (article.description if article else "") or "",
            "content": content}


def extract_url(url: str) -> dict:
    body, source = fetch_html(url)
    return {**extract_article(body, url=source), "source_url": source}


def extract_pasted_html(html: str) -> dict:
    return extract_article(html)


def extract_file(filename: str, data: bytes) -> str:
    return read_document(filename, data)[0]


def read_document(filename: str, data: bytes) -> tuple[str, str]:
    """Trả về (nội dung, tiêu đề ghi trong thông tin tệp PDF/DOCX — có thể rỗng)."""
    extension = Path(filename).suffix.lower()
    try:
        if extension == ".txt":
            if data.startswith((b"\xff\xfe", b"\xfe\xff")):
                return data.decode("utf-16"), ""
            return data.decode("utf-8-sig"), ""
        if extension == ".docx":
            from docx import Document

            with ZipFile(BytesIO(data)) as archive:
                if sum(item.file_size for item in archive.infolist()) > LIMITS["max_document_inflated_bytes"]:
                    raise ArticleError("Tệp DOCX quá lớn sau khi giải nén.")
            document = Document(BytesIO(data))
            content = "\n\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text.strip())
            return content, (document.core_properties.title or "").strip()
        if extension == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(data))
            if reader.is_encrypted:
                raise ArticleError("PDF được bảo vệ bằng mật khẩu.")
            if len(reader.pages) > LIMITS["max_pdf_pages"]:
                raise ArticleError(f"Chỉ hỗ trợ PDF tối đa {LIMITS['max_pdf_pages']} trang.")
            content = "\n\n".join(page.extract_text() or "" for page in reader.pages)
            if not content.strip():
                raise ArticleError("PDF không có lớp văn bản. Hãy dùng bản có thể bôi đen và sao chép chữ.")
            metadata = reader.metadata
            return content, str((metadata.title if metadata else "") or "").strip()
    except ArticleError:
        raise
    except UnicodeDecodeError as exc:
        raise ArticleError("Hãy lưu tệp TXT với mã hóa UTF-8 hoặc UTF-16 có BOM.") from exc
    except Exception as exc:
        raise ArticleError("Không đọc được tệp. Hãy kiểm tra định dạng và thử lại.") from exc
    raise ArticleError("Chỉ hỗ trợ tệp TXT, DOCX và PDF.")
