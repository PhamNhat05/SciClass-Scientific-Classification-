"""FastAPI entry point. Start with uvicorn backend.main:app."""

import logging
import re
from contextlib import asynccontextmanager
from threading import Lock
from time import monotonic
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from .articles import ArticleError, extract_file, extract_pasted_html, extract_url, looks_like_html
from .inference import load_model, signature
from .settings import LIMITS, MODEL_DIR, WEB_DIR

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
PREDICT_OPTIONS = {key: LIMITS[key] for key in ("academic_override", "low_confidence") if key in LIMITS}


class ModelStore:
    """Giữ mô hình đang dùng và tự nạp lại khi các tệp trong thư mục mô hình thay đổi."""

    check_every = 2.0  # giây

    def __init__(self, directory):
        self.directory = directory
        self.model = None
        self.status = "missing"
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
            marks = signature(self.directory)
            if marks != self.signature:
                self._reload(marks)
        return self.model

    def _reload(self, marks):
        try:
            model = load_model(self.directory)
        except FileNotFoundError as exc:
            if self.model is None:
                self.status = "missing"
            logger.info("Gói mô hình chưa đủ tệp: %s", exc)
        except Exception:
            # Có thể tệp đang được chép dở: giữ mô hình cũ; tệp đổi tiếp thì sẽ nạp lại.
            if self.model is None:
                self.status = "load_error"
            logger.exception("Không nạp được gói mô hình tại %s", self.directory)
        else:
            replaced = self.model is not None
            self.model, self.status = model, "ready"
            logger.info("%s mô hình từ %s", "Đã nạp lại" if replaced else "Đã nạp", self.directory)
        self.signature = marks


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = ModelStore(MODEL_DIR)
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


def split_title(content: str) -> tuple[str, str]:
    """Văn bản dán vào chat thường mở đầu bằng tiêu đề: lấy dòng đầu ngắn làm tiêu đề."""
    first, _, rest = content.partition("\n")
    first, rest = first.strip(), rest.strip()
    if rest and len(first) <= 200 and len(rest) >= 120 and not first.endswith((".", ":", ";", ",")):
        return first, rest
    return "", content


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
        content = await run_in_threadpool(extract_file, filename, bytes(data))
    except ArticleError as exc:
        raise HTTPException(422, str(exc)) from exc
    return checked_article(content=content, filename=filename)


def classify(article: Article, request: Request) -> dict:
    model = request.app.state.models.current()
    if model is None:
        raise HTTPException(503, "Mô hình chưa sẵn sàng. Chạy notebook trong Model/ để tạo gói mô hình.")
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
    title, content = split_title(article.content)
    if title:
        article = checked_article(content, title, filename=filename)
    prediction = await run_in_threadpool(classify, long_enough(article), request)
    return {"article": article, "prediction": prediction}
