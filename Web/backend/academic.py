"""Nhận diện văn bản học thuật (bài nghiên cứu khoa học) và ngôn ngữ đầu vào.

Mô hình phân loại được huấn luyện trên tin tức báo điện tử, nên lớp
"Khoa học – Công nghệ – Kỹ thuật" chủ yếu học từ vựng tin công nghệ
(điện thoại, viễn thông, chuyển đổi số...). Bài nghiên cứu khoa học có văn phong
và từ vựng khác hẳn nên hay bị xếp sai. Theo định nghĩa nhóm (README, bảng bốn nhóm chủ đề), nhóm 1
bao gồm "nghiên cứu, phát minh, công nghệ và phương pháp ... trong mọi ngành nghề",
vì vậy bài có cấu trúc của một công trình nghiên cứu được xếp vào nhóm 1.

Bộ nhận diện dựa trên cấu trúc bài (Tóm tắt, Từ khóa, Phương pháp, Tài liệu tham khảo...)
và dấu hiệu trích dẫn, thống kê; không dựa vào một từ khóa đơn lẻ như "nghiên cứu".
"""

import re
import unicodedata

# Tiêu đề mục đặc trưng của bài nghiên cứu (tiếng Việt và tiếng Anh).
SECTIONS = {
    "abstract": r"tóm tắt|abstract",
    "keywords": r"từ khóa|từ khoá|keywords?|key words|index terms",
    "intro": r"mở đầu|đặt vấn đề|giới thiệu|introduction|background",
    "objective": r"mục tiêu nghiên cứu|mục tiêu|objectives?|tổng quan tài liệu|tổng quan|literature review",
    "method": r"phương pháp nghiên cứu|vật liệu và phương pháp|đối tượng và phương pháp|"
              r"phương pháp thực nghiệm|cơ sở lý thuyết|methodology|materials and methods|methods|"
              r"proposed method|system model",
    "results": r"kết quả và thảo luận|kết quả nghiên cứu|kết quả thực nghiệm|"
               r"results and discussion|experimental results|experiments|results",
    "conclusion": r"kết luận|conclusions?",
    "references": r"tài liệu tham khảo|references|bibliography",
    "acknowledgement": r"lời cảm ơn|acknowledge?ments?",
}
# Tiêu đề mục đứng đầu dòng hoặc sau dấu câu, có thể đánh số (1., 2.1., II.), theo sau là : . — hoặc xuống dòng.
NUMBERING = r"(?:(?:\d+(?:\.\d+)*|[IVX]{1,4})\.?\s*)?"
SECTION_PATTERNS = {
    name: re.compile(rf"(?:^|\n|[.:;]\s)\s*{NUMBERING}(?:{pattern})\s*(?:[:.\n—–]|-\s)", re.IGNORECASE)
    for name, pattern in SECTIONS.items()
}
# Dấu hiệu văn bản luận văn, đồ án, báo cáo khoa học.
THESIS = re.compile(r"(?:^|\n)\s*chương\s+(?:\d+|[IVX]+)\b|\b(?:luận văn|luận án|đồ án tốt nghiệp|"
                    r"khóa luận tốt nghiệp|báo cáo tổng kết đề tài)\b", re.IGNORECASE)
# Những mục mạnh: hầu như chỉ có trong bài nghiên cứu.
STRONG = {"abstract", "keywords", "references", "method"}

CUES = {
    "citation": re.compile(r"\bet al\.?|\bvà cộng sự\b|\bvà cs\.|\[\d{1,3}(?:[,–-]\s?\d{1,3})*\]"),
    "doi": re.compile(r"\bdoi\s*[:.]|\b10\.\d{4,9}/\S+|\bissn\b|\barxiv\b", re.IGNORECASE),
    "statistics": re.compile(r"\bp\s?[<=>≤]\s?0[.,]\d|±|\bktc\s?95|\b95\s?% ci\b|\bOR\s?=|\bR\^?2\s?=|"
                             r"\b(?:RMSE|MAE|NSE|MAPE|F1-score|β)\s?=", re.IGNORECASE),
    "in_text_citation": re.compile(r"\((?:[A-ZĐ][^\W\d_]+(?:\s(?:và|and|&)\s[A-ZĐ][^\W\d_]+)?"
                                   r"(?:\s(?:và cs\.|et al\.))?,?\s(?:19|20)\d{2}[a-z]?;?\s?)+\)"),
    "authorial": re.compile(r"\b(?:nghiên cứu này|bài báo này|bài báo trình bày|bài báo đề xuất|"
                            r"chúng tôi đề xuất|nhóm tác giả|this paper|this study|in this work|we propose|"
                            r"our (?:model|method|approach))\b", re.IGNORECASE),
}

VI_LETTERS = set("ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ")


def detect_language(text: str) -> str:
    """Trả về 'vi' hoặc 'en' (ước lượng theo tỷ lệ từ có dấu tiếng Việt)."""
    words = re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", text[:20000]).lower())
    if len(words) < 20:
        return "vi"
    marked = sum(1 for word in words if any(ch in VI_LETTERS for ch in word))
    return "vi" if marked / len(words) >= 0.12 else "en"


def academic_signals(text: str) -> dict:
    text = unicodedata.normalize("NFC", text or "")
    sections = [name for name, pattern in SECTION_PATTERNS.items() if pattern.search(text)]
    if THESIS.search(text):
        sections.append("thesis")
    cues = {name: len(pattern.findall(text)) for name, pattern in CUES.items()}
    strong = [name for name in sections if name in STRONG]
    cue_kinds = sum(1 for count in cues.values() if count)
    score = 2 * len(strong) + (len(sections) - len(strong)) + min(cue_kinds, 3)
    citations = cues["citation"] + cues["in_text_citation"]
    is_academic = (len(strong) >= 2) or (len(strong) >= 1 and len(sections) >= 3) \
        or (len(strong) >= 1 and cue_kinds >= 2) \
        or (cue_kinds >= 3 and citations >= 2 and cues["statistics"] >= 1)
    return {"is_academic": is_academic, "score": score, "sections": sections,
            "cues": {name: count for name, count in cues.items() if count}}


SECTION_NAMES = {
    "abstract": "Tóm tắt", "keywords": "Từ khóa", "intro": "Mở đầu", "method": "Phương pháp",
    "results": "Kết quả", "conclusion": "Kết luận", "references": "Tài liệu tham khảo",
    "acknowledgement": "Lời cảm ơn", "objective": "Mục tiêu/Tổng quan", "thesis": "Cấu trúc luận văn",
}
CUE_NAMES = {"citation": "trích dẫn", "in_text_citation": "trích dẫn (Tác giả, năm)", "doi": "DOI/ISSN", "statistics": "chỉ số thống kê",
             "authorial": "văn phong công trình"}


def describe(signals: dict) -> list[str]:
    parts = [SECTION_NAMES[name] for name in signals["sections"]]
    parts += [CUE_NAMES[name] for name in signals["cues"]]
    return parts
