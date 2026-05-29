import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands

from mediapipe.python._framework_bindings import image as mp_image
from mediapipe.python._framework_bindings import image_frame as mp_image_frame
from mediapipe.tasks.python.core import base_options as mp_base
from mediapipe.tasks.python.vision import face_landmarker as mp_face_lm
from mediapipe.tasks.python.vision.core import vision_task_running_mode as mp_running

_FINGER_TIPS = (8, 12, 16, 20)
_FINGER_PIPS = (6, 10, 14, 18)

EMOTIONS = frozenset({"neutral", "happy", "sad", "angry", "sleeping"})

ACTIVITY_MIN_INTERVAL_SEC = 0.28
ACTIVITY_MAX_WIDTH = 720
FACE_MODEL = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
VOTE_WIN = 5
VOTE_NEEDED_EXPR = 2
VOTE_NEEDED_NEUTRAL = 2


def _screen_side(mp_label: str) -> str:
    return "right" if mp_label.lower() == "left" else "left"


def _scale_box(box: list[int], inv_scale: float) -> list[int]:
    if inv_scale == 1.0:
        return box
    return [int(v * inv_scale) for v in box]


def _resize_for_activity(frame_bgr, max_w: int = ACTIVITY_MAX_WIDTH):
    h, w = frame_bgr.shape[:2]
    if w <= max_w:
        return frame_bgr, 1.0
    scale = max_w / w
    nh = max(1, int(h * scale))
    small = cv2.resize(frame_bgr, (max_w, nh), interpolation=cv2.INTER_AREA)
    return small, 1.0 / scale


def _hand_bbox(hand_lms, w: int, h: int, pad: int = 20) -> list[int]:
    xs = [int(p.x * w) for p in hand_lms.landmark]
    ys = [int(p.y * h) for p in hand_lms.landmark]
    return [
        max(0, min(xs) - pad),
        max(0, min(ys) - pad),
        min(w, max(xs) + pad),
        min(h, max(ys) + pad),
    ]


def _count_fingers(hand_lms, handedness: str) -> int:
    lm = hand_lms.landmark
    n = 0
    if handedness == "Right":
        if lm[4].x < lm[3].x:
            n += 1
    else:
        if lm[4].x > lm[3].x:
            n += 1
    for tip, pip in zip(_FINGER_TIPS, _FINGER_PIPS):
        if lm[tip].y < lm[pip].y:
            n += 1
    return n


def _blendshape_map(categories) -> dict[str, float]:
    return {c.category_name: float(c.score) for c in categories}


def _classify_blendshapes(bs: dict[str, float]) -> str:
    def g(name: str) -> float:
        return bs.get(name, 0.0)

    blink_l = g("eyeBlinkLeft")
    blink_r = g("eyeBlinkRight")
    blink = max(blink_l, blink_r)
    blink_avg = (blink_l + blink_r) * 0.5

    smile = (g("mouthSmileLeft") + g("mouthSmileRight")) * 0.5
    frown = (g("mouthFrownLeft") + g("mouthFrownRight")) * 0.5
    brow_down = (g("browDownLeft") + g("browDownRight")) * 0.5
    brow_inner_up = g("browInnerUp")
    mouth_press = (g("mouthPressLeft") + g("mouthPressRight")) * 0.5
    squint = (g("eyeSquintLeft") + g("eyeSquintRight")) * 0.5
    mouth_lower = (g("mouthLowerDownLeft") + g("mouthLowerDownRight")) * 0.5
    nose_sneer = (g("noseSneerLeft") + g("noseSneerRight")) * 0.5
    cheek_squint = (g("cheekSquintLeft") + g("cheekSquintRight")) * 0.5

    if blink > 0.50 or (blink_avg > 0.38 and squint > 0.25):
        return "sleeping"

    if smile >= 0.45 and smile > frown + 0.18:
        return "happy"
    if smile >= 0.32 and frown < 0.12 and smile > brow_down + 0.08:
        return "happy"

    if smile >= 0.26 and smile >= frown:
        return "neutral"

    sad_score = (
        2.6 * max(0.0, frown - 0.06)
        + 2.2 * max(0.0, brow_inner_up - 0.08)
        + 1.3 * max(0.0, mouth_lower - 0.05)
        + 1.0 * max(0.0, frown - smile)
        - 1.2 * max(0.0, brow_down - 0.16)
        - 1.0 * max(0.0, mouth_press - 0.14)
        - 0.7 * max(0.0, nose_sneer - 0.10)
    )
    angry_score = (
        2.7 * max(0.0, brow_down - 0.14)
        + 2.1 * max(0.0, mouth_press - 0.12)
        + 1.4 * max(0.0, squint - 0.10)
        + 1.1 * max(0.0, nose_sneer - 0.06)
        + 0.8 * max(0.0, cheek_squint - 0.06)
        - 1.3 * max(0.0, brow_inner_up - 0.14)
        - 0.9 * max(0.0, smile - 0.10)
    )

    inner_over_down = brow_inner_up - brow_down
    down_over_inner = brow_down - brow_inner_up

    if (
        frown >= 0.16
        and brow_inner_up >= 0.12
        and inner_over_down >= 0.02
        and mouth_press < 0.28
        and smile < 0.22
    ):
        return "sad"
    if (
        brow_down >= 0.20
        and mouth_press >= 0.14
        and down_over_inner >= -0.02
        and squint >= 0.10
        and smile < 0.20
    ):
        return "angry"

    sad_signal = brow_inner_up >= 0.10 or frown >= 0.22 or mouth_lower >= 0.12
    if sad_signal and sad_score >= 0.34 and sad_score >= angry_score + 0.06:
        return "sad"
    angry_signal = brow_down >= 0.18 or mouth_press >= 0.16 or squint >= 0.14
    if angry_signal and angry_score >= 0.32 and angry_score >= sad_score + 0.06:
        return "angry"
    if sad_score >= 0.48 and sad_score > angry_score:
        return "sad"
    if angry_score >= 0.45 and angry_score > sad_score:
        return "angry"

    return "neutral"


class ActivityClassifier:
    def __init__(self, min_interval_sec: float = ACTIVITY_MIN_INTERVAL_SEC):
        self._min_interval = min_interval_sec
        self._last_run = 0.0
        self._cache: tuple[str, dict, list] = (
            "neutral",
            {"fingers_left": 0, "fingers_right": 0, "hand": ""},
            [],
        )
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        self._vote_hist: deque[str] = deque(maxlen=VOTE_WIN)
        self._published = "neutral"
        self._face_lm = self._create_face_landmarker()

    def _create_face_landmarker(self):
        if not FACE_MODEL.is_file():
            return None
        opts = mp_face_lm.FaceLandmarkerOptions(
            base_options=mp_base.BaseOptions(model_asset_path=str(FACE_MODEL)),
            running_mode=mp_running.VisionTaskRunningMode.IMAGE,
            output_face_blendshapes=True,
            num_faces=1,
        )
        return mp_face_lm.FaceLandmarker.create_from_options(opts)

    def _detect_emotion(self, frame_bgr) -> str:
        if self._face_lm is None:
            return "neutral"
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if not rgb.flags["C_CONTIGUOUS"]:
            rgb = np.ascontiguousarray(rgb)
        mp_img = mp_image.Image(
            image_format=mp_image_frame.ImageFormat.SRGB,
            data=rgb,
        )
        result = self._face_lm.detect(mp_img)
        if not result.face_blendshapes:
            return "neutral"
        bs = _blendshape_map(result.face_blendshapes[0])
        return _classify_blendshapes(bs)

    def _publish(self, raw: str) -> str:
        if raw.startswith("hand_raised"):
            self._published = raw
            self._vote_hist.clear()
            return self._published

        if raw not in EMOTIONS:
            raw = "neutral"

        self._vote_hist.append(raw)
        if len(self._vote_hist) < 2:
            self._published = raw
            return self._published

        counts: dict[str, int] = {}
        for label in self._vote_hist:
            counts[label] = counts.get(label, 0) + 1

        best = max(counts, key=counts.get)
        best_n = counts[best]
        if best == self._published:
            return self._published

        need = VOTE_NEEDED_NEUTRAL if best == "neutral" else VOTE_NEEDED_EXPR
        if best_n >= need:
            self._published = best
        return self._published

    def _run_pipeline(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        scores = {"fingers_left": 0, "fingers_right": 0, "hand": ""}
        raw = "neutral"
        hands_out: list[dict] = []

        pres = self.pose.process(rgb)
        left_up = right_up = False
        if pres.pose_landmarks:
            lm = pres.pose_landmarks.landmark
            left_up = lm[15].y < lm[11].y - 0.03
            right_up = lm[16].y < lm[12].y - 0.03

        hres = self.hands.process(rgb)
        if hres.multi_hand_landmarks and hres.multi_handedness:
            for hand_lms, handed in zip(hres.multi_hand_landmarks, hres.multi_handedness):
                mp_side = handed.classification[0].label
                side = _screen_side(mp_side)
                fingers = _count_fingers(hand_lms, mp_side)
                hands_out.append({
                    "side": side,
                    "box": _hand_bbox(hand_lms, w, h),
                    "fingers": fingers,
                })
                if side == "left":
                    scores["fingers_left"] = max(scores["fingers_left"], fingers)
                else:
                    scores["fingers_right"] = max(scores["fingers_right"], fingers)

        if left_up and right_up:
            raw = "hand_raised_both"
            scores["hand"] = "both"
        elif left_up:
            raw = "hand_raised_left"
            scores["hand"] = "left"
        elif right_up:
            raw = "hand_raised_right"
            scores["hand"] = "right"
        else:
            raw = self._detect_emotion(frame_bgr)

        activity = self._publish(raw)
        return activity, scores, hands_out

    def classify(self, frame_bgr):
        now = time.monotonic()
        if now - self._last_run < self._min_interval:
            return self._cache

        small, inv_scale = _resize_for_activity(frame_bgr)
        activity, scores, hands_out = self._run_pipeline(small)

        if inv_scale != 1.0:
            for hand in hands_out:
                hand["box"] = _scale_box(hand["box"], inv_scale)

        self._cache = (activity, scores, hands_out)
        self._last_run = now
        return self._cache
