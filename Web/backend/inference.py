"""Nạp và dùng gói mô hình.

* Model/artifacts/sciclass (Model/SciClass.ipynb): mô hình ghép. Mô hình 1 xếp văn bản vào 5 nhóm
  (4 nhóm tin báo và nhóm 4 Bài nghiên cứu); văn bản thuộc nhóm 4 được Mô hình 2 xếp vào 6 lĩnh vực.
* Model/artifacts/news: mô hình tin báo 4 nhóm cũ, chỉ dùng khi chưa có gói sciclass.

Mọi nhãn đều do mô hình đưa ra; academic.py chỉ trích tóm tắt và liệt kê dấu hiệu để hiển thị.
"""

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

from .academic import academic_signals, describe, detect_language, paper_parts

logger = logging.getLogger(__name__)

MODEL_FILES = ("news_classifier.joblib", "labels.json", "news_preprocessing.py")
OPTIONAL_FILES = ("model_metadata.json", "calibration.json")
SCICLASS_FILES = ("sciclass.joblib", "labels.json", "news_preprocessing.py", "sciclass_model.py")
SCIENCE_LABEL = 1  # Khoa học – Công nghệ – Kỹ thuật (chỉ dùng với mô hình tin báo cũ)
NOT_VIETNAMESE = ("Văn bản có vẻ không phải tiếng Việt. Các mô hình chỉ được huấn luyện trên văn bản tiếng Việt, "
                  "nên kết quả kém tin cậy.")


def softmax(scores: np.ndarray) -> np.ndarray:
    shifted = np.exp(scores - scores.max())
    return shifted / shifted.sum()


def class_probabilities(pipeline, temperature: float | None, text: str) -> tuple[list[int], np.ndarray, bool]:
    classifier = pipeline[-1]
    classes = [int(value) for value in classifier.classes_]
    if hasattr(classifier, "predict_proba"):
        return classes, pipeline.predict_proba([text])[0], True
    scores = pipeline.decision_function([text])[0]
    return classes, softmax(scores / (temperature or 1.0)), temperature is not None


def signals_of(title: str, description: str, content: str) -> tuple[dict, dict]:
    signals = academic_signals("\n".join(filter(None, (title, description, content))))
    return signals, {"detected": signals["is_academic"], "signals": describe(signals)}


@dataclass(frozen=True)
class Model:
    """Mô hình tin báo 4 nhóm."""
    pipeline: Any
    labels: dict[int, str]
    article_text: Callable[..., str]
    info: dict
    temperature: float | None  # None: mô hình tự có predict_proba hoặc chưa hiệu chỉnh

    def probabilities(self, text: str) -> tuple[list[int], np.ndarray, bool]:
        return class_probabilities(self.pipeline, self.temperature, text)

    def predict(self, *, title: str, description: str, content: str, options: dict,
                standalone: bool = True) -> dict:
        text = self.article_text(title, description, content)
        if not text:
            raise ValueError("Nội dung bài báo rỗng.")
        classes, probs, calibrated = self.probabilities(text)
        order = np.argsort(-probs)
        model_label = classes[int(order[0])]
        confidence = float(probs[order[0]])

        language = detect_language(content)
        signals, academic = signals_of(title, description, content)

        label_id, decided_by = model_label, "model"
        if standalone and signals["is_academic"] and options.get("academic_override", False):
            label_id, decided_by = SCIENCE_LABEL, "academic"

        warnings = []
        if language != "vi":
            warnings.append(NOT_VIETNAMESE)
        if standalone and signals["is_academic"] and decided_by == "model":
            warnings.append("Văn bản có cấu trúc bài nghiên cứu khoa học, trong khi mô hình chỉ được huấn luyện trên tin báo: "
                            "kết quả với loại văn bản này kém tin cậy.")
        if decided_by == "model" and confidence < options.get("low_confidence", 0.6):
            warnings.append("Mô hình phân vân giữa các nhóm; nên đọc lại bài để kiểm tra.")

        return {
            "kind": "news",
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
            "router": None,
        }


@dataclass(frozen=True)
class SciModel:
    """Mô hình ghép do Model/SciClass.ipynb xuất: Mô hình 1 (5 nhóm) rồi, nếu là bài nghiên cứu, Mô hình 2 (6 lĩnh vực)."""
    model: Any  # sciclass_model.SciClassifier
    article_text: Callable[..., str]
    info: dict
    paper_group: int

    @property
    def labels(self) -> dict[int, str]:
        return self.model.groups

    @property
    def fields(self) -> dict[int, str]:
        return self.model.fields

    def predict(self, *, title: str, description: str, content: str, options: dict) -> dict:
        news_text = self.article_text(title, description, content)
        if not news_text:
            raise ValueError("Nội dung bài báo rỗng.")
        # Bài nghiên cứu được học ở dạng tiêu đề + từ khóa + tóm tắt: với PDF/DOCX nguyên bài, trích đúng các phần này.
        parts = paper_parts(content)
        abstract_found = bool(parts["abstract"])
        text = self.article_text(title, parts["keywords"], parts["abstract"]) if abstract_found else news_text
        model = self.model
        groups = model.group_proba([text])[0]
        group_order = np.argsort(-groups)
        group = model.group_classes[int(group_order[0])]
        p_paper = float(groups[model.group_classes.index(self.paper_group)])
        group_calibrated = model.group_temperature is not None or hasattr(model.group[-1], "predict_proba")
        language = detect_language(content)
        _, academic = signals_of(title, description, content)
        router = {"probability_paper": p_paper, "abstract_found": abstract_found, "calibrated": group_calibrated}
        warnings = [NOT_VIETNAMESE] if language != "vi" else []
        if abs(p_paper - 0.5) < options.get("paper_margin", 0.15):
            warnings.append(f"Mô hình 1 phân vân giữa tin báo và bài nghiên cứu (xác suất bài nghiên cứu {p_paper:.0%}).")
        low = options.get("low_confidence", 0.6)
        if group != self.paper_group:
            confidence = float(groups[group_order[0]])
            if confidence < low:
                warnings.append("Mô hình phân vân giữa các nhóm; nên đọc lại bài để kiểm tra.")
            return {
                "kind": "news", "label_id": group, "label_name": model.groups[group], "decided_by": "model",
                "model_label_id": group, "model_label_name": model.groups[group], "confidence": confidence,
                "calibrated": group_calibrated,
                "probabilities": [{"label_id": c, "label_name": model.groups[c], "probability": float(groups[i])}
                                  for i, c in enumerate(model.group_classes)],
                "academic": academic, "language": language, "warnings": warnings, "router": router,
            }
        fields = model.field_proba([text])[0]
        field_order = np.argsort(-fields)
        field = model.field_classes[int(field_order[0])]
        confidence = float(fields[field_order[0]])
        if not abstract_found:
            warnings.append("Không tìm thấy mục Tóm tắt; Mô hình 2 dùng cả văn bản thay cho tiêu đề + từ khóa + tóm tắt, "
                            "nên kết quả có thể kém chính xác hơn.")
        if confidence < low:
            warnings.append("Mô hình 2 phân vân giữa các lĩnh vực; bài có thể mang tính liên ngành.")
        return {
            "kind": "paper", "label_id": field, "label_name": model.fields[field], "decided_by": "model",
            "model_label_id": field, "model_label_name": model.fields[field], "confidence": confidence,
            "calibrated": model.field_temperature is not None or hasattr(model.field[-1], "predict_proba"),
            "probabilities": [{"label_id": c, "label_name": model.fields[c], "probability": float(fields[i])}
                              for i, c in enumerate(model.field_classes)],
            "academic": academic, "language": language, "warnings": warnings, "router": router,
            "paper": {"abstract_found": abstract_found, "keywords": parts["keywords"]},
        }


def import_module_from(directory: Path, name: str):
    """Nạp mô-đun đi kèm gói (pipeline và mô hình ghép tham chiếu tới chúng khi giải nén joblib)."""
    path = directory / f"{name}.py"
    sys.path.insert(0, str(directory.resolve()))
    sys.modules.pop(name, None)  # luôn dùng mã đi kèm gói hiện tại
    write_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # không tạo __pycache__ trong gói
    try:
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != path.resolve():
            raise ImportError(f"Python đã nạp {name} từ thư mục khác.")
        return module
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = write_bytecode


def require(directory: Path, names: tuple[str, ...]) -> dict[str, Path]:
    paths = {name: directory / name for name in names}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    return paths


def load_model(directory: Path) -> Model:
    paths = require(directory, MODEL_FILES)
    labels = {int(key): value for key, value in json.loads(
        paths["labels.json"].read_text(encoding="utf-8")
    ).items()}
    if set(labels) != {0, 1, 2, 3} or any(not isinstance(name, str) or not name.strip()
                                            for name in labels.values()):
        raise ValueError("labels.json phải khai báo đủ bốn nhóm.")
    preprocessing = import_module_from(directory, "news_preprocessing")
    pipeline = joblib.load(paths["news_classifier.joblib"])
    if set(pipeline.classes_) != set(labels):
        raise ValueError("Các lớp trong mô hình không khớp labels.json.")
    calibration = read_calibration(directory)
    temperature = temperature_for(calibration, paths["news_classifier.joblib"])
    return Model(pipeline, labels, preprocessing.article_text, read_info(directory), temperature)


def load_sciclass(directory: Path) -> SciModel:
    require(directory, SCICLASS_FILES)
    preprocessing = import_module_from(directory, "news_preprocessing")
    module = import_module_from(directory, "sciclass_model")
    model = joblib.load(directory / "sciclass.joblib")
    if not hasattr(model, "group_proba") or module.PAPER_GROUP not in model.group_classes:
        raise ValueError("sciclass.joblib không phải mô hình ghép SciClass hợp lệ.")
    return SciModel(model, preprocessing.article_text, read_sciclass_info(directory), module.PAPER_GROUP)


def read_calibration(directory: Path) -> dict:
    try:
        return json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def temperature_for(calibration: dict, model_file: Path) -> float | None:
    """Hệ số nhiệt độ, chỉ khi calibration khớp đúng mô hình đang nạp (so mã băm)."""
    if calibration.get("method") != "temperature":
        return None
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    if calibration.get("model_sha256") != digest:
        logger.warning("calibration.json không khớp %s; xác suất hiển thị chưa được hiệu chỉnh.", model_file.name)
        return None
    temperature = float(calibration.get("temperature", 0))
    return temperature if temperature > 0 else None


def read_metadata(directory: Path) -> dict:
    try:
        return json.loads((directory / "model_metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def read_info(directory: Path) -> dict:
    """Tóm tắt model_metadata.json của mô hình tin báo để hiển thị trên web."""
    metadata = read_metadata(directory)
    test = metadata.get("test_metrics") or {}
    return {
        "candidate": (metadata.get("selection") or {}).get("candidate"),
        "trained_at_utc": metadata.get("trained_at_utc"),
        "test_macro_f1": test.get("macro_f1"),
        "test_accuracy": test.get("accuracy"),
    }


def read_sciclass_info(directory: Path) -> dict:
    metadata = read_metadata(directory)
    group, field = metadata.get("group_model") or {}, metadata.get("field_model") or {}
    group_test = group.get("test_metrics") or {}
    field_test = field.get("test_metrics") or {}
    return {
        "candidate": (group.get("selection") or {}).get("candidate"),
        "trained_at_utc": group.get("trained_at_utc"),
        "test_macro_f1": group_test.get("macro_f1"),
        "test_accuracy": group_test.get("accuracy"),
        "system_accuracy": (metadata.get("system_metrics") or {}).get("accuracy_10_labels"),
        "papers": {
            "field_candidate": (field.get("selection") or {}).get("candidate"),
            "field_test_macro_f1": (field_test.get("test") or {}).get("macro_f1"),
            "field_unseen_macro_f1": (field_test.get("test_unseen") or {}).get("macro_f1"),
        },
    }


def signature(directory: Path, names: tuple[str, ...] = (*MODEL_FILES, *OPTIONAL_FILES)) -> tuple:
    """Dấu vết các tệp của gói mô hình; đổi khi notebook lắp mô hình mới."""
    marks = []
    for name in names:
        try:
            stat = (directory / name).stat()
            marks.append((name, stat.st_mtime_ns, stat.st_size))
        except OSError:
            marks.append((name, None, None))
    return tuple(marks)


def sciclass_signature(directory: Path) -> tuple:
    return signature(directory, (*SCICLASS_FILES, "model_metadata.json"))
