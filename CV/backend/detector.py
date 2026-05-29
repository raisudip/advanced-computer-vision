from pathlib import Path

from ultralytics import YOLO

CONF_THRESHOLD = 0.50
YOLO_IMGSZ = 512

DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "yolo26n.pt"

TARGET_CLASSES = frozenset({
    "person",
    "car",
    "chair",
    "cell phone",
    "scissors",
    "clock",
    "toothbrush",
    "bus",
    "dog",
    "cat",
})


class ObjectDetector:
    def __init__(self, weights: str | Path | None = None):
        weights = Path(weights) if weights else DEFAULT_WEIGHTS
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")
        self.model = YOLO(str(weights))
        self.names = self.model.names
        model_labels = frozenset(self.names.values())
        self.target_classes = TARGET_CLASSES & model_labels
        if not self.target_classes:
            self.target_classes = model_labels

    def detect(self, frame_bgr):
        results = self.model(
            frame_bgr, conf=CONF_THRESHOLD, imgsz=YOLO_IMGSZ, verbose=False
        )[0]
        objects, people = [], []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = self.names[cls_id]
            if label not in self.target_classes:
                continue
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            entry = {
                "label": label,
                "confidence": round(conf, 3),
                "box": [x1, y1, x2, y2],
            }
            if label == "person":
                people.append(entry)
            else:
                objects.append(entry)
        return objects, people

    def supported_labels(self) -> list[str]:
        return sorted(self.target_classes)
