
"""Mô hình SciClass: ghép Mô hình 1 (5 nhóm) và Mô hình 2 (6 lĩnh vực) thành một mô hình 10 nhãn.

Dự đoán theo hai bước: Mô hình 1 chọn nhóm; nếu là nhóm 4 (Bài nghiên cứu) thì Mô hình 2 chọn lĩnh vực.
Nhãn đầu ra: "news:0".."news:3" (nhóm tin) và "paper:1".."paper:6" (lĩnh vực bài nghiên cứu).
"""
import numpy as np

PAPER_GROUP = 4


def calibrated_probabilities(pipeline, temperature, texts):
    classifier = pipeline[-1]
    if hasattr(classifier, "predict_proba"):
        return pipeline.predict_proba(texts)
    scores = np.atleast_2d(pipeline.decision_function(texts)) / (temperature or 1.0)
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


class SciClassifier:
    def __init__(self, group, field, groups, fields, group_temperature=None, field_temperature=None):
        self.group, self.field = group, field
        self.groups = {int(k): v for k, v in groups.items()}
        self.fields = {int(k): v for k, v in fields.items()}
        self.group_temperature, self.field_temperature = group_temperature, field_temperature
        self.group_classes = [int(c) for c in group[-1].classes_]
        self.field_classes = [int(c) for c in field[-1].classes_]
        self.labels_ = [f"news:{c}" for c in self.group_classes if c != PAPER_GROUP] + \
                       [f"paper:{c}" for c in self.field_classes]

    def label_name(self, label):
        kind, value = label.split(":")
        return self.groups[int(value)] if kind == "news" else self.fields[int(value)]

    def group_proba(self, texts):
        return calibrated_probabilities(self.group, self.group_temperature, texts)

    def field_proba(self, texts):
        return calibrated_probabilities(self.field, self.field_temperature, texts)

    def predict_proba(self, texts):
        """Xác suất 10 nhãn: nhóm tin giữ nguyên, lĩnh vực = P(bài nghiên cứu) × P(lĩnh vực | bài nghiên cứu)."""
        group = self.group_proba(texts)
        field = self.field_proba(texts)
        paper = group[:, self.group_classes.index(PAPER_GROUP)][:, None]
        news_columns = [i for i, c in enumerate(self.group_classes) if c != PAPER_GROUP]
        return np.hstack([group[:, news_columns], paper * field])

    def predict(self, texts):
        """Hai bước: nhóm theo Mô hình 1; chỉ văn bản rơi vào nhóm 4 mới được Mô hình 2 xếp lĩnh vực."""
        texts = list(texts)
        groups = [int(g) for g in self.group.predict(texts)]
        labels = [f"news:{g}" for g in groups]
        papers = [i for i, g in enumerate(groups) if g == PAPER_GROUP]
        if papers:
            for i, field in zip(papers, self.field.predict([texts[i] for i in papers])):
                labels[i] = f"paper:{int(field)}"
        return np.array(labels)
