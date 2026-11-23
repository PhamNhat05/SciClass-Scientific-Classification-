"""FastAPI entry point. Start with uvicorn backend.main:app."""

import logging
import re
from pathlib import Path
from contextlib import asynccontextmanager
from threading import Lock
from time import monotonic
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from .articles import ArticleError, read_document, extract_pasted_html, extract_url, looks_like_html
from .inference import load_model, load_sciclass, sciclass_signature, signature
from .settings import LIMITS, MODEL_DIR, SCICLASS_DIR, WEB_DIR

logger = logging.getLogger(__name__)
ShortText = Annotated[str, StringConstraints(max_length=4000)]
ArticleBody = Annotated[str, StringConstraints(max_length=LIMITS["max_article_chars"])]


class Article(BaseModel):
    title: ShortText = ""
    description: ShortText = ""
    content: ArticleBody
    source_url: str | None = None
    filename: str | None = None


class UrlInput(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


class ChatInput(BaseModel):
    """Một tin nhắn trong khung chat: đường dẫn bài báo, văn bản thường hoặc mã HTML."""
    message: ArticleBody = Field(min_length=1)


class PageInput(BaseModel):
    """Trang báo do trình duyệt của người dùng gửi sang (nút trên thanh dấu trang)."""
    url: str = Field(min_length=1, max_length=2048)
    html: str = Field(min_length=1, max_length=LIMITS.get("max_page_html_chars", 4_000_000))


URL_ONLY = re.compile(r"^https?://\S+$", re.IGNORECASE)
PREDICT_OPTIONS = {key: LIMITS[key] for key in ("academic_override", "low_confidence", "paper_margin") if key in LIMITS}


class ModelStore:
    """Giữ mô hình đang dùng và tự nạp lại khi các tệp trong thư mục mô hình thay đổi.

    Ưu tiên gói ghép Model/artifacts/sciclass (5 nhóm, nhóm 4 được xếp tiếp vào 6 lĩnh vực).
    Chưa có gói này thì dùng mô hình tin báo 4 nhóm cũ trong Model/artifacts/news.
    """

    check_every = 2.0  # giây

    def __init__(self, directory, news_directory):
        self.directory = directory
        self.news_directory = news_directory
        self.model = None
        self.kind = None  # "sciclass" hoặc "news"
        self.status = "missing"
        self.paper_status = "missing"
        self.signature = None
        self.checked_at = float("-inf")
        self.lock = Lock()

    def current(self):
        if monotonic() - self.checked_at < self.check_every:
            return self.model
        with self.lock:
            if monotonic() - self.checked_at < self.check_every:
                return self.model
            self.checked_at = monotonic()
            marks = (sciclass_signature(self.directory), signature(self.news_directory))
            if marks != self.signature:
                self._reload(marks)
        return self.model

    def _reload(self, marks):
        replaced = self.model is not None
        try:
            model, kind = load_sciclass(self.directory), "sciclass"
        except FileNotFoundError as exc:
            logger.info("Chưa có gói SciClass (%s); thử mô hình tin báo cũ.", exc)
            self.paper_status = "missing"
            try:
                model, kind = load_model(self.news_directory), "news"
            except FileNotFoundError as news_exc:
                if self.model is None:
                    self.status = "missing"
                logger.info("Gói mô hình chưa đủ tệp: %s", news_exc)
                self.signature = marks
                return
            except Exception:
                if self.model is None:
                    self.status = "load_error"
                logger.exception("Không nạp được gói mô hình tại %s", self.news_directory)
                self.signature = marks
                return
        except Exception:
            # Có thể tệp đang được chép dở: giữ mô hình cũ; tệp đổi tiếp thì sẽ nạp lại.
            if self.model is None:
                self.status = "load_error"
            self.paper_status = "load_error"
            logger.exception("Không nạp được gói SciClass tại %s", self.directory)
            self.signature = marks
            return
        self.model, self.kind, self.status = model, kind, "ready"
        if kind == "sciclass":
            self.paper_status = "ready"
        logger.info("%s %s", "Đã nạp lại" if replaced else "Đã nạp",
                    "mô hình ghép SciClass" if kind == "sciclass" else "mô hình tin báo 4 nhóm (chưa có gói SciClass)")
        self.signature = marks


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = ModelStore(SCICLASS_DIR, MODEL_DIR)
    app.state.models.current()
    app.state.predict_lock = Lock()
    yield


app = FastAPI(title="NewsClassifier", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIR / "frontend"), name="static")


def checked_article(content: str, title: str = "", description: str = "", **metadata) -> Article:
    content = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not any(character.isalpha() for character in content):
        raise HTTPException(422, "Nội dung bài viết rỗng hoặc không có chữ.")
    if "\x00" in content:
        raise HTTPException(422, "Nội dung chứa ký tự không hợp lệ.")
    if len(content) > LIMITS["max_article_chars"]:
        raise HTTPException(413, f"Nội dung vượt giới hạn {LIMITS['max_article_chars']:,} ký tự.")
    if len(title.strip()) > 4000 or len(description.strip()) > 4000:
        raise HTTPException(413, "Tiêu đề hoặc mô tả vượt giới hạn 4.000 ký tự.")
    return Article(content=content, title=title.strip(), description=description.strip(), **metadata)


# Dấu hiệu chắc chắn của đầu trang tạp chí: dòng đầu có các dấu hiệu này thì không phải tiêu đề.
JOURNAL_LINE = re.compile(
    r"\bissn\b|\bisbn\b|\bdoi\b|\bvol\.|tạp chí khoa học|journal of|proceedings|https?://|www\.|@|©",
    re.IGNORECASE,
)
# Các dòng đầu trang khác của bài tạp chí, luận văn (tên tạp chí, số tập, trường, khoa, tác giả, ngày nhận bài,
# tiêu đề mục): bỏ qua khi tìm tiêu đề phía dưới. Tên trường, khoa, viện chỉ tính khi đứng đầu dòng, vì tiêu đề thật
# vẫn có thể chứa "khoa học", "bệnh viện", "sinh viên đại học".
HEADER_LINE = re.compile(
    JOURNAL_LINE.pattern + r"|tạp chí|journal|hội nghị khoa học|hội thảo|tham luận|bài viết tham gia|kỷ yếu|\btập\s*\d|\bsố\s*\d+\s*[(/]|"
    r"\btrang\s*\d|\bpp\.|nhận bài|duyệt đăng|ngày nhận|received|accepted|available online|e-?mail|"
    r"^\W*\d*\W*(trường|khoa|viện|học viện|bộ môn|phòng thí nghiệm|đại học|university|faculty|department)\b|"
    r"^(tóm tắt|abstract|từ khóa|từ khoá|keywords|tác giả|authors?|chương\s+\d)|^\d+(\.\d+)*\.?\s",
    re.IGNORECASE,
)


def letter_ratio(line: str) -> float:
    compact = line.replace(" ", "")
    return sum(character.isalpha() for character in compact) / max(len(compact), 1)


def heading_like(line: str) -> bool:
    """Dòng đầu bài có thể là tiêu đề: ngắn, nhiều chữ cái, không phải số trang hay ký hiệu lẻ."""
    ends_like_sentence = line.endswith((":", ";", ",")) or (line.endswith(".") and not line.endswith(".."))
    return (8 <= len(line) <= 200 and len(line.split()) >= 2 and letter_ratio(line) >= 0.6
            and not ends_like_sentence)


def title_like(line: str) -> bool:
    """Dòng nằm sau phần đầu trang có thể là tiêu đề bài nghiên cứu."""
    return (15 <= len(line) <= 250 and len(line.split()) >= 3 and letter_ratio(line) >= 0.75
            and not line.endswith((".", ":", ";", ",")) and not HEADER_LINE.search(line))


def is_upper(line: str) -> bool:
    letters = [character for character in line if character.isalpha()]
    return bool(letters) and sum(character.isupper() for character in letters) / len(letters) >= 0.8


def split_title(content: str) -> tuple[str, str]:
    """Đoán tiêu đề của văn bản dán vào chat hoặc đọc từ tệp. Trả về (tiêu đề, nội dung).

    Tin báo thường mở đầu bằng tiêu đề, nên dòng đầu được dùng (và bỏ khỏi nội dung) khi nó trông như tiêu đề.
    Bài nghiên cứu, luận văn hay bản PDF thường mở đầu bằng số trang, tên tạp chí, ISSN...: khi đó tìm dòng
    giống tiêu đề trong 15 dòng đầu và giữ nguyên nội dung. Không chắc chắn thì để trống tiêu đề.
    """
    lines = [(index, line.strip()) for index, line in enumerate(content.splitlines()) if line.strip()]
    if len(lines) < 2:
        return "", content
    first_index, first = lines[0]
    rest = "\n".join(content.splitlines()[first_index + 1:]).strip()
    if heading_like(first) and len(rest) >= 120 and not JOURNAL_LINE.search(first):
        return first, rest
    for position, (_, line) in enumerate(lines[1:15], start=1):
        if not title_like(line):
            continue
        title = line
        # Tiêu đề viết hoa trong PDF thường bị ngắt thành nhiều dòng: ghép các dòng viết hoa liền sau.
        for _, following in lines[position + 1:position + 4]:
            if not (is_upper(title) and is_upper(following)) or HEADER_LINE.search(following):
                break
            if len(title) + len(following) > 250:
                break
            title = f"{title} {following}"
        return title, content.strip()
    return "", content


def title_from_filename(filename: str) -> str:
    stem = re.sub(r"^[0-9a-f]{8}-", "", Path(filename).stem)  # bỏ tiền tố mã ngẫu nhiên kiểu "1a2b3c4d-"
    words = re.sub(r"[_\-]+", " ", stem).split()
    return " ".join(words) if len(words) >= 3 and letter_ratio(stem) >= 0.6 else ""


def usable_metadata_title(title: str) -> str:
    title = " ".join(title.split())
    if (not title or title.lower().startswith(("microsoft word", "untitled", "document", "slide"))
            or title.lower().endswith((".doc", ".docx", ".pdf", ".tex")) or not title_like(title)):
        return ""
    return title


def article_from_text(content: str, title: str = "", description: str = "") -> Article:
    if looks_like_html(content):
        try:
            extracted = extract_pasted_html(content)
        except ArticleError as exc:
            raise HTTPException(422, str(exc)) from exc
        return checked_article(extracted["content"], title.strip() or extracted["title"],
                               description.strip() or extracted["description"])
    return checked_article(content, title, description)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB_DIR / "frontend/index.html")


@app.get("/api/health")
def health(request: Request):
    store = request.app.state.models
    model = store.current()
    return {
        "status": "ok",
        "model_ready": model is not None,
        "model_status": store.status,
        "labels": model.labels if model is not None else None,
        "fields": getattr(model, "fields", None),
        "model_kind": store.kind,
        "paper_model_status": store.paper_status,
        "model_info": model.info if model is not None else None,
    }


@app.post("/api/articles/text", response_model=Article)
def article_text(article: Article):
    return article_from_text(article.content, article.title, article.description)


@app.post("/api/articles/url", response_model=Article)
def article_url(payload: UrlInput):
    try:
        return checked_article(**extract_url(payload.url.strip()))
    except ArticleError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/articles/upload", response_model=Article, openapi_extra={"requestBody": {
    "required": True, "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
}})
async def article_upload(request: Request, filename: Annotated[str, Query(min_length=1, max_length=255)]):
    return await read_upload(request, filename)


async def read_upload(request: Request, filename: str) -> Article:
    max_bytes = LIMITS["max_upload_bytes"]
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > max_bytes:
            raise HTTPException(413, f"Tệp vượt giới hạn {max_bytes / 2**20:g} MB.")
        data.extend(chunk)
    if not data:
        raise HTTPException(422, "Tệp rỗng.")
    try:
        content, metadata_title = await run_in_threadpool(read_document, filename, bytes(data))
    except ArticleError as exc:
        raise HTTPException(422, str(exc)) from exc
    title, body = split_title(content.replace("\r\n", "\n").replace("\r", "\n"))
    if not title:
        title = usable_metadata_title(metadata_title) or title_from_filename(filename)
        body = content
    return checked_article(content=body, title=title, filename=filename)


def classify(article: Article, request: Request) -> dict:
    model = request.app.state.models.current()
    if model is None:
        raise HTTPException(503, "Mô hình chưa sẵn sàng. Chạy các notebook trong Model/ để tạo gói mô hình.")
    try:
        with request.app.state.predict_lock:
            return model.predict(title=article.title, description=article.description,
                                 content=article.content, options=PREDICT_OPTIONS)
    except Exception as exc:
        logger.exception("Dự đoán không thành công")
        raise HTTPException(500, "Không thể phân loại bài viết. Kiểm tra log backend.") from exc


@app.post("/api/predict")
def predict(article: Article, request: Request):
    return classify(checked_article(article.content, article.title, article.description), request)


def long_enough(article: Article) -> Article:
    minimum = LIMITS.get("min_chat_chars", 80)
    if len(article.content) < minimum:
        raise HTTPException(422, f"Nội dung quá ngắn để phân loại ({len(article.content)} ký tự). Hãy dán toàn bộ "
                                 "bài báo, gửi đường dẫn hoặc đính kèm tệp.")
    return article


@app.post("/api/chat")
def chat(payload: ChatInput, request: Request):
    """Nhận một tin nhắn chat, tự nhận biết URL hay văn bản, trả về bài đã trích xuất và kết quả phân loại."""
    message = payload.message.strip()
    if URL_ONLY.match(message):
        try:
            article = checked_article(**extract_url(message))
        except ArticleError as exc:
            raise HTTPException(422, str(exc)) from exc
    elif looks_like_html(message):
        article = article_from_text(message)
    else:
        message = message.replace("\r\n", "\n").replace("\r", "\n")
        title, content = split_title(message)
        article = article_from_text(content, title)
    return {"article": long_enough(article), "prediction": classify(article, request)}


@app.post("/api/chat/page")
def chat_page(payload: PageInput, request: Request):
    """Nhận mã HTML của trang báo mà người dùng đang mở trên trình duyệt, bóc bài rồi phân loại."""
    if not URL_ONLY.match(payload.url.strip()):
        raise HTTPException(422, "Địa chỉ trang không hợp lệ.")
    try:
        extracted = extract_pasted_html(payload.html)
    except ArticleError as exc:
        raise HTTPException(422, str(exc)) from exc
    article = checked_article(extracted["content"], extracted["title"], extracted["description"],
                              source_url=payload.url.strip())
    return {"article": long_enough(article), "prediction": classify(article, request)}


@app.post("/api/chat/upload", openapi_extra={"requestBody": {
    "required": True, "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
}})
async def chat_upload(request: Request, filename: Annotated[str, Query(min_length=1, max_length=255)]):
    article = await read_upload(request, filename)
    prediction = await run_in_threadpool(classify, long_enough(article), request)
    return {"article": article, "prediction": prediction}
