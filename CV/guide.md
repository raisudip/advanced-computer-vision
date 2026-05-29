# Windows Setup

**Needs:** Python 3.10/3.11 (64-bit), Unity **6000.4.7f1**, `models\yolo26n.pt` + `models\face_landmarker.task`

**Copy to Windows:** `backend\`, `models\`, `CV-Sudip\` — skip `backend\venv\` and `CV-Sudip\Library\`

---

## Backend

```powershell
cd C:\path\to\CV
python -m venv venv
.\venv\Scripts\Activate.ps1
```
```powershell
pip install --upgrade pip
pip install -r backend\requirements.txt
```

Missing `face_landmarker.task`:

```powershell
New-Item -ItemType Directory -Force -Path models
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -OutFile "models\face_landmarker.task"
```

Copy `yolo26n.pt` into `models\` from the Mac if needed.

```powershell
cd backend
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Check: http://127.0.0.1:8000/health

---

## Unity

1. Install [Unity Hub](https://unity.com/download) → Editor **6000.4.7f1** (+ Windows Build Support)
2. Hub → **Add** → `C:\path\to\CV\CV-Sudip`
3. **File → Open Scene** → `Assets/Scenes/ARmain.unity`
4. Hierarchy → **ARSystem** → Inspector:
   - **Backend Url:** `http://127.0.0.1:8000/predict`
   - **Anchor Class:** `chair` (not `laptop`) — or `cell phone`, `clock`, `person`, `car`, `bus`, `dog`, `cat`, `scissors`, `toothbrush`
5. Start backend, then **Play**

**Build .exe:** File → Build Settings → Windows → add `ARmain.unity` → Build. Run backend before the exe.

---

## Run (each time)

```powershell
cd C:\path\to\CV
.\venv\Scripts\Activate.ps1
cd backend
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Unity Hub → `CV-Sudip` → Play
