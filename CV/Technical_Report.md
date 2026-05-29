# Table of Contents

- [Chapter 1 Introduction](#chapter-1-introduction)
- [Chapter 2 Setup Process](#chapter-2-setup-process)
  - [2.1 Install Python and Dependencies](#21-install-python-and-dependencies)
  - [2.2 Run the Backend](#22-run-the-backend)
  - [2.3 Setup Unity Frontend](#23-setup-unity-frontend)
  - [2.4 Build the Application](#24-build-the-application)
- [Chapter 3 Activity in the Object Detected and How AR Overlays Were Integrated](#chapter-3-activity-in-the-object-detected-and-how-ar-overlays-were-integrated)
- [Chapter 4 Challenges Encountered and How They Were Addressed](#chapter-4-challenges-encountered-and-how-they-were-addressed)
- [Chapter 5 Conclusion and Potential Future Improvements](#chapter-5-conclusion-and-potential-future-improvements)
- [References](#references)

---

## Chapter 1 Introduction

This project implements a real-time Augmented Reality (AR) system combining object detection with human activity recognition over a live webcam feed. A Python FastAPI backend performs inference; a Unity frontend captures frames and renders AR overlays. YOLO26n detects objects; MediaPipe Pose, Hands, and Face Landmarker classify person activity. Results—bounding boxes, emotions, gestures, and a 3D model anchored to a target object—are displayed interactively in Unity.

---

## Chapter 2 Setup Process

### 2.1 Install Python and Dependencies

- Create virtual environment: `python -m venv venv`
- Activate: `source venv/bin/activate` (Mac/Linux) or `venv\Scripts\activate` (Windows)
- Install packages: `pip install -r backend/requirements.txt`
- Place model weights in `models/`: `yolo26n.pt`, `face_landmarker.task`

### 2.2 Run the Backend

- FastAPI app in `backend/main.py` exposes `POST /predict`
- Processing: decode JPEG frame, run YOLO26n (confidence 0.5, image size 512), then activity pipeline on detected persons
- Return JSON: `objects`, `people` (activity, scores, hands), and `meta` (dimensions, latency)
- Run: `uvicorn main:app --reload` from the `backend/` directory

### 2.3 Setup Unity Frontend

- Unity 2022+ project with `UnityAR.cs` attached to a scene object
- Full-screen `RawImage` displays `WebCamTexture` (960×540, mirrored via UV flip)
- Script captures frames, encodes JPEG, sends via `WWWForm` to the backend every ~0.22 s
- JSON parsed by `PredictJsonParser.cs`; overlays drawn in `OnGUI`

### 2.4 Build the Application

- File → Build Settings → add open scene
- Platform: PC, Mac & Linux Standalone
- Build to folder; run the backend first, then the executable for full AR functionality

---

## Chapter 3 Activity in the Object Detected and How AR Overlays Were Integrated

**Object detection.** The `ObjectDetector` class loads YOLO26n (`yolo26n.pt`) through the Ultralytics API. Each frame is processed at 512 px input size with confidence threshold 0.5; non-maximum suppression is applied internally. Detections are filtered to ten target classes—person, car, chair, cell phone, scissors, clock, toothbrush, bus, dog, and cat—and returned as label, confidence, and bounding-box coordinates. Person detections are routed separately for activity analysis.

**Activity recognition.** For each detected person, `ActivityClassifier` runs a multi-stage MediaPipe pipeline. Pose landmarks compare wrist and shoulder heights to detect raised left, right, or both hands. When no raise is detected, Face Landmarker extracts 52 facial blendshape coefficients mapped to five emotions—neutral, happy, sad, angry, and sleeping—via threshold rules. Hands counts extended fingers per hand with side-specific thumb checks. A sliding-window vote (five frames, two votes required) and a 0.28 s throttle reduce label flicker without delaying gesture output.

**AR overlay integration.** Unity captures webcam frames at 960×540, encodes JPEG, and posts them to `/predict` every ~0.22 s. Responses drive two overlay layers. `OnGUI` draws smoothed bounding boxes mapped from image to screen through a letterboxed feed rect, with horizontal mirroring to match the flipped webcam; green borders label objects, cyan/orange borders mark hands, and a bottom banner plus HUD panel show colour-coded activity text. A 3D model anchors in world space at the screen centre of a configured target class: `ScreenToWorldPoint` positions it, `LookAt` orients it toward the camera, and bounding-box area scales its size. Users rotate, zoom, and swap model variants via mouse and keyboard.

---

## Chapter 4 Challenges Encountered and How They Were Addressed

- **Mirror-induced left/right reversal.** The webcam feed is horizontally flipped for a natural mirror view, inverting MediaPipe handedness labels. Corrected by mapping MediaPipe Left/Right to screen-side right/left in `_screen_side`, and inverting X coordinates in `BoxToGuiRect`.
- **Overlay misalignment.** Letterboxing from aspect-ratio fitting caused boxes to drift. A shared `ComputeFeedRect` calculates the displayed feed region; all GUI rectangles map through it using image dimensions from response metadata.
- **Activity label instability.** Rapid emotion changes caused flickering. Temporal voting on the backend and an `activityHoldSec` buffer on the frontend stabilise the displayed label; gesture detections bypass the vote queue for immediate response.
- **Inference latency.** Running pose, hands, and face models every frame overloaded the server. Activity classification is throttled to ~3.5 Hz and downscaled to 720 px width, with hand boxes re-scaled to full resolution afterward.
- **HTTP upload errors.** Multipart field mismatches caused 422 responses. Standardising on FastAPI `UploadFile` with Unity `WWWForm.AddBinaryData("file", …)` resolved the issue.

---

## Chapter 5 Conclusion and Potential Future Improvements

This project successfully integrates YOLO object detection and MediaPipe-based activity recognition into a responsive AR application. The client–server architecture keeps heavy inference off the Unity main thread while maintaining interactive 3D overlays and real-time 2D annotations.

Future improvements include migrating to AR Foundation for mobile spatial anchors, running on-device inference (TensorFlow Lite or ONNX Runtime) to remove network latency, adding full-body pose gestures, training a dedicated emotion model, and integrating OCR to read text on detected objects.

---

## References

[1] Ultralytics, "YOLO26: Real-Time Object Detection," Ultralytics Documentation, 2025. [Online]. Available: https://docs.ultralytics.com/models/yolo26/

[2] Google, "Face Landmarker – MediaPipe Solutions," MediaPipe Documentation, 2024. [Online]. Available: https://developers.google.com/mediapipe/solutions/vision/face_landmarker

[3] Google, "Pose Landmarker – MediaPipe Solutions," MediaPipe Documentation, 2024. [Online]. Available: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker

[4] Google, "Hand Landmarks – MediaPipe Solutions," MediaPipe Documentation, 2024. [Online]. Available: https://developers.google.com/mediapipe/solutions/vision/hand_landmarker

[5] Unity Technologies, "Unity Manual – WebCamTexture," Unity 2022.3 Documentation, 2025. [Online]. Available: https://docs.unity3d.com/Manual/class-WebCamTexture.html

[6] S. Ramsdale et al., "FastAPI," FastAPI Documentation, 2024. [Online]. Available: https://fastapi.tiangolo.com/
