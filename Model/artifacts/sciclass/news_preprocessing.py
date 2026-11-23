import unicodedata
from underthesea import word_tokenize


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def article_text(title="", description="", content=""):
    body = clean(content)
    unique = []
    for value in (clean(title), clean(description)):
        if value and value.casefold() not in body.casefold() and all(
            value.casefold() not in part.casefold() for part in unique
        ):
            unique.append(value)
    return "\n".join([*unique, body]).strip()


def segment(text):
    return word_tokenize(clean(text).lower(), format="text")


def segment_batch(texts):
    return [segment(text) for text in texts]


def predict_article(pipeline, title="", description="", content=""):
    if not clean(content):
        raise ValueError("Nội dung bài báo rỗng.")
    return int(pipeline.predict([article_text(title, description, content)])[0])
