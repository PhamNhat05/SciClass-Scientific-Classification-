"""Load and use the model bundle exported by Model/NewsClassifier.ipynb."""

import hashlib
import importlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np

from .academic import academic_signals, describe, detect_language

logger = logging.getLogger(__name__)

MODEL_FILES = ("news_classifier.joblib", "labels.json", "news_preprocessing.py")
OPTIONAL_FILES = ("model_metadata.json", "calibration.json")
SCIENCE_LABEL = 1  # Khoa học – Công nghệ – Kỹ thuật


def softmax(scores: np.ndarray) -> np.ndarray:
    shifted = np.exp(scores - scores.max())
    return shifted / shifted.sum()


@dataclass(frozen=True)
class Model:
    pipeline: Any
    labels: dict[int, str]
    article_text: Callable[..., str]
    info: dict
    temperature: float | None  # None: mô hình tự có predict_proba hoặc chưa hiệu chỉnh

    def probabilities(self, text: str) -> tuple[list[int], np.ndarray, bool]:
        classifier = self.pipeline[-1]
        classes = [int(value) for value in classifier.classes_]
        if hasattr(classifier, "predict_proba"):
            return classes, self.pipeline.predict_proba([text])[0], True
        scores = self.pipeline.decision_function([text])[0]
        calibrated = self.temperature is not None
        return classes, softmax(scores / (self.temperature or 1.0)), calibrated

    def predict(self, *, title: str, description: str, content: str, options: dict) -> dict:
        text = self.article_text(title, description, content)
        if not text:
            raise ValueError("Nội dung bài báo rỗng.")
        classes, probs, calibrated = self.probabilities(text)
        order = np.argsort(-probs)
        model_label = classes[int(order[0])]
        confidence = float(probs[order[0]])

        language = detect_language(content)
        signals = academic_signals("\n".join(filter(None, (title, description, content))))
        academic = {"detected": signals["is_academic"], "signals": describe(signals)}

        label_id, decided_by = model_label, "model"
        if signals["is_academic"] and options.get("academic_override", True):
            label_id, decided_by = SCIENCE_LABEL, "academic"

        warnings = []
        if language != "vi":
            warnings.append("Văn bản có vẻ không phải tiếng Việt. Mô hình chỉ được huấn luyện trên báo tiếng Việt, "
                            "nên chủ đề dự đoán từ mô hình kém tin cậy.")
        if decided_by == "model" and confidence < options.get("low_confidence", 0.6):
            warnings.append("Mô hình phân vân giữa các nhóm; nên đọc lại bài để kiểm tra.")

        return {
            "label_id": label_id,
            "label_name": self.labels[label_id],
            "decided_by": decided_by,
            "model_label_id": model_label,
            "model_label_name": self.labels[model_label],
            "confidence": confidence,
            "calibrated": calibrated,
            "probabilities": [
                {"label_id": label, "label_name": self.labels[label], "probability": float(probs[index])}
                for index, label in enumerate(classes)
            ],
            "academic": academic,
            "language": language,
            "warnings": warnings,
        }


def load_model(directory: Path) -> Model:
    paths = {name: directory / name for name in MODEL_FILES}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(", ".join(missing))

    labels = {int(key): value for key, value in json.loads(
        paths["labels.json"].read_text(encoding="utf-8")
    ).items()}
    if set(labels) != {0, 1, 2, 3} or any(not isinstance(name, str) or not name.strip()
                                            for name in labels.values()):
        raise ValueError("labels.json phải khai báo đủ bốn nhóm.")
    sys.path.insert(0, str(directory.resolve()))
    sys.modules.pop("news_preprocessing", None)  # luôn dùng mã tiền xử lý đi kèm gói hiện tại
    write_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # không tạo __pycache__ trong gói
    try:
        preprocessing = importlib.import_module("news_preprocessing")
        if Path(preprocessing.__file__).resolve() != paths["news_preprocessing.py"].resolve():
            raise ImportError("Python đã nạp news_preprocessing từ thư mục khác.")
        pipeline = joblib.load(paths["news_classifier.joblib"])
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = write_bytecode
    if set(pipeline.classes_) != set(labels):
        raise ValueError("Các lớp trong mô hình không khớp labels.json.")
    temperature = read_temperature(directory, paths["news_classifier.joblib"])
    return Model(pipeline, labels, preprocessing.article_text, read_info(directory), temperature)


def read_temperature(directory: Path, model_file: Path) -> float | None:
    """Đọc hệ số nhiệt độ từ calibration.json, chỉ khi tệp này khớp đúng mô hình đang nạp."""
    try:
        calibration = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if calibration.get("method") != "temperature":
        return None
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    if calibration.get("model_sha256") != digest:
        logger.warning("calibration.json không khớp mô hình hiện tại; xác suất hiển thị chưa được hiệu chỉnh.")
        return None
    temperature = float(calibration.get("temperature", 0))
    return temperature if temperature > 0 else None


def read_info(directory: Path) -> dict:
    """Tóm tắt model_metadata.json để hiển thị trên web; thiếu tệp thì trả về rỗng."""
    try:
        metadata = json.loads((directory / "model_metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    test = metadata.get("test_metrics") or {}
    return {
        "candidate": (metadata.get("selection") or {}).get("candidate"),
        "trained_at_utc": metadata.get("trained_at_utc"),
        "test_macro_f1": test.get("macro_f1"),
        "test_accuracy": test.get("accuracy"),
    }


def signature(directory: Path) -> tuple:
    """Dấu vết các tệp của gói mô hình; đổi khi notebook lắp mô hình mới."""
    marks = []
    for name in (*MODEL_FILES, *OPTIONAL_FILES):
        try:
            stat = (directory / name).stat()
            marks.append((name, stat.st_mtime_ns, stat.st_size))
        except OSError:
            marks.append((name, None, None))
    return tuple(marks)
