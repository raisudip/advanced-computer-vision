import logging
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from activity import ActivityClassifier
from detector import ObjectDetector

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ar_backend")

activity_clf = ActivityClassifier()
detector = ObjectDetector()

app = FastAPI(title="AR Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    t0 = time.time()
    warnings: list[str] = []

    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")

    arr = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="invalid image")

    h, w = frame.shape[:2]

    try:
        objects, people = detector.detect(frame)
    except Exception as exc:
        logger.exception("object detection failed")
        return JSONResponse(status_code=500, content={"error": f"detection failed: {exc}"})

    activity, scores, hands = "neutral", {}, []
    try:
        activity, scores, hands = activity_clf.classify(frame)
    except Exception as exc:
        logger.warning("activity classification failed: %s", exc)
        warnings.append(f"activity failed: {exc}")

    people_out = []
    for i, person in enumerate(people):
        people_out.append({
            "box": person["box"],
            "activity": activity,
            "scores": scores,
            "hands": hands if i == 0 else [],
        })

    latency_ms = round((time.time() - t0) * 1000, 1)
    meta = {"width": w, "height": h, "latency_ms": latency_ms}
    if warnings:
        meta["warnings"] = warnings

    logger.info(
        "predict latency_ms=%.1f objects=%d people=%d",
        latency_ms,
        len(objects),
        len(people_out),
    )

    return {"objects": objects, "people": people_out, "meta": meta}
