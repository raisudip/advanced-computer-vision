using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.UI;

public class UnityAR : MonoBehaviour
{
    [Header("Backend")]
    public string backendUrl = "http://127.0.0.1:8000/predict";
    [Tooltip("Seconds between /predict calls. Object boxes update at this rate; activity is slower on the server.")]
    public float postIntervalSec = 0.22f;
    public float requestTimeoutSec = 2f;

    [Header("Activity display")]
    [Tooltip("Short hold so activity can change but not flicker every frame.")]
    public float activityHoldSec = 0.18f;

    [Header("Display")]
    [Tooltip("Lower = smoother object box tracking")]
    [Range(0.08f, 0.5f)]
    public float objectSmoothing = 0.11f;
    [Range(0.15f, 0.6f)]
    public float handSmoothing = 0.32f;
    public int borderThickness = 3;
    public int hudFontSize = 46;
    public int labelFontSize = 30;
    public int handLabelFontSize = 26;

    [Header("Camera")]
    [Tooltip("Lower resolution = less CPU for capture/encode and faster /predict. 960×540 is a good balance.")]
    public int camWidth = 960;
    public int camHeight = 540;
    public int camFps = 30;
    [Range(50, 95)]
    public int jpegQuality = 75;

    [Header("AR anchor")]
    public string anchorClass = "laptop";
    public Transform modelAnchor;
    public Transform modelVariantB;
    public float anchorDistance = 2.5f;
    public float baseModelScale = 0.35f;

    [Header("Interaction")]
    public float rotateSpeed = 120f;
    public float scaleStep = 0.05f;
    public float minScale = 0.1f;
    public float maxScale = 2f;

    WebCamTexture _webCam;
    Texture2D _frameTex;
    bool _cameraReady;
    bool _requestInFlight;
    string _status = "Starting…";
    PredictResponse _last;
    float _nextPostTime;
    float _fpsSmoothed;
    int _selected = -1;
    bool _showInfo;
    int _modelVariant;
    Vector2 _dragPrev;
    bool _draggingModel;
    GUIStyle _boxStyle;
    GUIStyle _labelStyle;
    GUIStyle _labelBgStyle;
    GUIStyle _bannerStyle;
    GUIStyle _panelStyle;
    GUIStyle _hudStyle;
    GUIStyle _handLabelStyle;
    GUIStyle _hudTitleStyle;
    Texture2D _whiteTex;
    Texture2D _bannerTex;
    Texture2D _panelBgTex;
    Texture2D _panelAccentTex;
    string _rawJsonDebug = "";
    string _displayActivity = "neutral";
    float _displayActivityUntil;
    RawImage _videoRaw;
    AspectRatioFitter _videoFitter;
    RectTransform _videoRect;
    readonly Dictionary<string, float[]> _smoothBoxes = new Dictionary<string, float[]>();
    readonly List<Rect> _boxHitRects = new List<Rect>(32);

    Rect _cachedFeedRect;
    int _cachedImgW = 1;
    int _cachedImgH = 1;
    bool _layoutMetricsValid;
    int _lastWebCamW;
    int _lastWebCamH;
    int _lastWebCamRot = -1;

    GUIStyle _hudBodyStyle;
    GUIStyle _richPanelStyle;
    GUIStyle _shadowScratch;
    int _stylesScreenW;
    int _stylesScreenH;

    void Start()
    {
        SetupBlackBackground();
        CreateVideoCanvas();

        if (modelAnchor == null)
        {
            var go = GameObject.CreatePrimitive(PrimitiveType.Cube);
            go.name = "ARModel";
            Destroy(go.GetComponent<Collider>());
            modelAnchor = go.transform;
            modelAnchor.localScale = Vector3.one * baseModelScale;
        }

        StartCoroutine(InitWebCam());
    }

    IEnumerator InitWebCam()
    {
        if (WebCamTexture.devices.Length == 0)
        {
            _status = "No webcam found";
            yield break;
        }

        _webCam = new WebCamTexture(WebCamTexture.devices[0].name, camWidth, camHeight, camFps);
        _webCam.Play();
        while (!_webCam.didUpdateThisFrame)
            yield return null;

        EnsureFrameTexture();
        if (_videoRaw != null)
            _videoRaw.texture = _webCam;
        _lastWebCamW = _webCam.width;
        _lastWebCamH = _webCam.height;
        _lastWebCamRot = _webCam.videoRotationAngle;
        UpdateWebcamLayout();
        _cameraReady = true;
        _status = "Camera live — waiting for backend…";
        _nextPostTime = Time.time;
    }

    void EnsureFrameTexture()
    {
        if (_webCam == null || _webCam.width <= 16)
            return;
        if (_frameTex != null &&
            _frameTex.width == _webCam.width &&
            _frameTex.height == _webCam.height)
            return;
        if (_frameTex != null)
            Destroy(_frameTex);
        _frameTex = new Texture2D(_webCam.width, _webCam.height, TextureFormat.RGB24, false);
    }

    void SetupBlackBackground()
    {
        var cam = Camera.main;
        if (cam == null)
            return;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = Color.black;
    }

    void CreateVideoCanvas()
    {
        var canvasGo = new GameObject("AR_VideoCanvas");
        var canvas = canvasGo.AddComponent<Canvas>();
        canvas.renderMode = RenderMode.ScreenSpaceOverlay;
        canvas.sortingOrder = -100;

        var scaler = canvasGo.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920, 1080);

        var imgGo = new GameObject("WebcamFeed");
        imgGo.transform.SetParent(canvasGo.transform, false);
        _videoRect = imgGo.AddComponent<RectTransform>();
        _videoRect.anchorMin = Vector2.zero;
        _videoRect.anchorMax = Vector2.one;
        _videoRect.offsetMin = Vector2.zero;
        _videoRect.offsetMax = Vector2.zero;

        _videoRaw = imgGo.AddComponent<RawImage>();
        _videoRaw.color = Color.white;
        _videoFitter = imgGo.AddComponent<AspectRatioFitter>();
        _videoFitter.aspectMode = AspectRatioFitter.AspectMode.EnvelopeParent;
    }

    void UpdateWebcamLayout()
    {
        if (_webCam == null || _videoFitter == null || _webCam.width < 16)
            return;

        int rot = _webCam.videoRotationAngle;
        float ratio = (float)_webCam.width / _webCam.height;
        if (rot == 90 || rot == 270)
            ratio = 1f / ratio;
        _videoFitter.aspectRatio = Mathf.Max(ratio, 0.01f);
        _videoRect.localEulerAngles = new Vector3(0f, 0f, -rot);

        _videoRaw.uvRect = new Rect(1f, 0f, -1f, 1f);
    }

    void Update()
    {
        if (_webCam == null || !_webCam.isPlaying || !_cameraReady)
            return;

        if (_webCam.width != _lastWebCamW || _webCam.height != _lastWebCamH ||
            _webCam.videoRotationAngle != _lastWebCamRot)
        {
            _lastWebCamW = _webCam.width;
            _lastWebCamH = _webCam.height;
            _lastWebCamRot = _webCam.videoRotationAngle;
            UpdateWebcamLayout();
        }

        _fpsSmoothed = Mathf.Lerp(_fpsSmoothed, 1f / Mathf.Max(Time.deltaTime, 1e-4f), 0.08f);

        if (Time.time >= _nextPostTime && !_requestInFlight && _frameTex != null)
        {
            _nextPostTime = Time.time + postIntervalSec;
            StartCoroutine(PostFrame());
        }

        HandleModelInteraction();
        SyncOverlayLayoutCache();
        UpdateModelAnchor();
    }

    IEnumerator PostFrame()
    {
        if (_webCam == null || _webCam.width <= 16)
            yield break;

        EnsureFrameTexture();
        if (_frameTex == null)
            yield break;

        _requestInFlight = true;
        _frameTex.SetPixels(_webCam.GetPixels());
        _frameTex.Apply();
        byte[] jpg = _frameTex.EncodeToJPG(jpegQuality);

        var form = new WWWForm();
        form.AddBinaryData("file", jpg, "frame.jpg", "image/jpeg");

        using var req = UnityWebRequest.Post(backendUrl, form);
        req.timeout = Mathf.CeilToInt(requestTimeoutSec);
        yield return req.SendWebRequest();

        if (req.result == UnityWebRequest.Result.Success)
        {
            try
            {
                _rawJsonDebug = req.downloadHandler.text;
                _last = PredictJsonParser.Parse(_rawJsonDebug);
                UpdateDisplayedActivity();
                if (_last?.meta != null)
                    _status = $"OK  {_last.meta.latency_ms:F0} ms  FPS~{_fpsSmoothed:F0}";
                else
                    _status = "OK — parse warning (see HUD)";
            }
            catch (Exception e)
            {
                _status = "Bad JSON from backend";
                Debug.LogWarning(e);
            }
        }
        else
        {
            _last = null;
            _status = "Backend offline – camera only";
        }

        _requestInFlight = false;
    }

    void HandleModelInteraction()
    {
        if (modelAnchor == null)
            return;

        float scroll = ARInputCompat.ScrollY;
        if (Mathf.Abs(scroll) > 0.01f)
        {
            float s = Mathf.Clamp(modelAnchor.localScale.x + scroll * scaleStep, minScale, maxScale);
            modelAnchor.localScale = Vector3.one * s;
        }

        if (ARInputCompat.PlusHeld)
        {
            float s = Mathf.Clamp(modelAnchor.localScale.x + scaleStep * Time.deltaTime * 4f, minScale, maxScale);
            modelAnchor.localScale = Vector3.one * s;
        }
        if (ARInputCompat.MinusHeld)
        {
            float s = Mathf.Clamp(modelAnchor.localScale.x - scaleStep * Time.deltaTime * 4f, minScale, maxScale);
            modelAnchor.localScale = Vector3.one * s;
        }

        if (ARInputCompat.MouseLeftDown && !IsOverAnyBox(ScreenToGuiMouse(ARInputCompat.MousePosition)))
        {
            _draggingModel = true;
            _dragPrev = ARInputCompat.MousePosition;
        }
        if (ARInputCompat.MouseLeftUp)
            _draggingModel = false;

        if (_draggingModel && ARInputCompat.MouseLeftHeld)
        {
            Vector2 pos = ARInputCompat.MousePosition;
            Vector2 delta = pos - _dragPrev;
            _dragPrev = pos;
            modelAnchor.Rotate(Vector3.up, -delta.x * rotateSpeed * Time.deltaTime, Space.World);
            modelAnchor.Rotate(Vector3.right, delta.y * rotateSpeed * Time.deltaTime, Space.World);
        }

        if (ARInputCompat.MPressed)
            ToggleModelVariant();
    }

    void ToggleModelVariant()
    {
        if (modelVariantB == null)
            return;
        _modelVariant = 1 - _modelVariant;
        modelAnchor.gameObject.SetActive(_modelVariant == 0);
        modelVariantB.gameObject.SetActive(_modelVariant == 1);
        if (_modelVariant == 1)
            modelVariantB.position = modelAnchor.position;
        modelVariantB.localScale = modelAnchor.localScale;
        modelVariantB.rotation = modelAnchor.rotation;
    }

    void UpdateModelAnchor()
    {
        if (_last == null || _last.meta == null || modelAnchor == null || Camera.main == null)
            return;

        DetectedObject target = FindAnchorTarget(_last.objects);
        if (target?.box == null || target.box.Length < 4)
        {
            modelAnchor.gameObject.SetActive(false);
            if (modelVariantB != null)
                modelVariantB.gameObject.SetActive(false);
            return;
        }

        modelAnchor.gameObject.SetActive(_modelVariant == 0);
        if (modelVariantB != null)
            modelVariantB.gameObject.SetActive(_modelVariant == 1);

        var rect = BoxToGuiRect(target.box);
        float cx = rect.center.x;
        float cy = Screen.height - rect.center.y;

        var cam = Camera.main;
        Vector3 screen = new Vector3(cx, cy, anchorDistance);
        Vector3 world = cam.ScreenToWorldPoint(screen);

        Transform active = _modelVariant == 0 ? modelAnchor : modelVariantB;
        active.position = world;
        active.LookAt(cam.transform);

        float boxArea = Mathf.Max(rect.width * rect.height, 1f);
        float scale = baseModelScale * Mathf.Sqrt(boxArea) / 120f;
        if (!_draggingModel && Mathf.Abs(ARInputCompat.ScrollY) < 0.01f)
            active.localScale = Vector3.one * Mathf.Clamp(scale, minScale, maxScale);
    }

    DetectedObject FindAnchorTarget(DetectedObject[] objects)
    {
        if (objects == null)
            return null;
        foreach (var o in objects)
            if (o.label == anchorClass)
                return o;
        return null;
    }

    static string ActivityDisplayName(string activity)
    {
        if (string.IsNullOrEmpty(activity))
            return "NEUTRAL";
        return activity.ToUpperInvariant().Replace("_", " ");
    }

    static Color ActivityColor(string activity)
    {
        if (string.IsNullOrEmpty(activity))
            return Color.white;
        string a = activity.ToLowerInvariant();
        if (a.Contains("happy"))
            return new Color(1f, 0.92f, 0.25f);
        if (a.Contains("sad"))
            return new Color(0.45f, 0.75f, 1f);
        if (a.Contains("angry"))
            return new Color(1f, 0.45f, 0.35f);
        if (a.Contains("hand"))
            return new Color(0.35f, 0.9f, 1f);
        if (a.Contains("sleep"))
            return new Color(0.75f, 0.75f, 0.85f);
        return new Color(0.85f, 1f, 0.9f);
    }

    void UpdateDisplayedActivity()
    {
        if (_last?.people == null || _last.people.Length == 0)
            return;

        string incoming = string.IsNullOrEmpty(_last.people[0].activity)
            ? "neutral"
            : _last.people[0].activity;

        if (incoming != _displayActivity)
        {
            _displayActivity = incoming;
            _displayActivityUntil = Time.time + activityHoldSec;
        }
        else
            _displayActivityUntil = Time.time + activityHoldSec;
    }

    string PrimaryActivity() => ActivityDisplayName(_displayActivity);

    void OnGUI()
    {
        GUI.depth = 10;
        InitStyles();
        SyncOverlayLayoutCache();
        DrawDetections();
        DrawHud();
        DrawBanner();
        DrawInfoPanel();
    }

    void SyncOverlayLayoutCache()
    {
        _layoutMetricsValid = false;
        if (_last?.meta == null)
            return;

        _cachedImgW = Mathf.Max(_last.meta.width, 1);
        _cachedImgH = Mathf.Max(_last.meta.height, 1);
        _cachedFeedRect = ComputeFeedRect(_cachedImgW, _cachedImgH);
        _layoutMetricsValid = true;
    }

    static Rect ComputeFeedRect(int imgW, int imgH, int screenW = 0, int screenH = 0)
    {
        if (screenW <= 0)
            screenW = Screen.width;
        if (screenH <= 0)
            screenH = Screen.height;

        float imgAspect = imgW / (float)Mathf.Max(imgH, 1);
        float scrAspect = screenW / (float)Mathf.Max(screenH, 1);

        if (imgAspect > scrAspect)
        {
            float w = screenW;
            float h = w / imgAspect;
            return new Rect(0f, (screenH - h) * 0.5f, w, h);
        }

        float height = screenH;
        float width = height * imgAspect;
        return new Rect((screenW - width) * 0.5f, 0f, width, height);
    }

    float LayoutScale =>
        Mathf.Clamp(Mathf.Min(Screen.width / 1920f, Screen.height / 1080f), 0.72f, 1.35f);

    void InitStyles()
    {
        if (_boxStyle != null && _stylesScreenW == Screen.width && _stylesScreenH == Screen.height)
            return;

        if (_boxStyle != null)
            DestroyGuiBrushes();

        _stylesScreenW = Screen.width;
        _stylesScreenH = Screen.height;
        float ls = LayoutScale;
        int lf = Mathf.Max(12, Mathf.RoundToInt(labelFontSize * ls));
        int hf = Mathf.Max(14, Mathf.RoundToInt(handLabelFontSize * ls));
        int hud = Mathf.Max(16, Mathf.RoundToInt(hudFontSize * ls));
        int bannerFs = Mathf.Max(18, Mathf.RoundToInt(36 * ls));

        _whiteTex = new Texture2D(1, 1);
        _whiteTex.SetPixel(0, 0, Color.white);
        _whiteTex.Apply();

        _bannerTex = MakeTex(new Color(0.03f, 0.05f, 0.09f, 0.94f));
        _panelBgTex = MakeTex(new Color(0.02f, 0.03f, 0.06f, 0.92f));
        _panelAccentTex = MakeTex(new Color(0.25f, 0.88f, 1f, 1f));

        _shadowScratch = new GUIStyle(GUI.skin.label);

        _boxStyle = new GUIStyle(GUI.skin.box);
        _labelStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = lf,
            fontStyle = FontStyle.Bold,
            normal = { textColor = new Color(1f, 0.95f, 0.2f) }
        };
        _labelBgStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = lf,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleLeft,
            normal = { textColor = Color.white },
            richText = true
        };
        _bannerStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = bannerFs,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleCenter,
            normal = { textColor = Color.white },
            richText = true
        };
        _panelStyle = new GUIStyle(GUI.skin.box)
        {
            fontSize = Mathf.Max(12, Mathf.RoundToInt(17 * ls)),
            fontStyle = FontStyle.Bold,
            wordWrap = true,
            padding = new RectOffset(14, 14, 12, 12),
            normal = { textColor = Color.white, background = MakeTex(new Color(0f, 0f, 0f, 0.92f)) }
        };
        _hudTitleStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = Mathf.Max(18, Mathf.RoundToInt((hudFontSize + 4) * ls)),
            fontStyle = FontStyle.Bold,
            normal = { textColor = new Color(0.35f, 0.9f, 1f) }
        };
        _hudStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = hud,
            fontStyle = FontStyle.Bold,
            wordWrap = true,
            alignment = TextAnchor.UpperLeft,
            normal = { textColor = Color.white },
            richText = true
        };
        _hudBodyStyle = new GUIStyle(_hudStyle)
        {
            richText = true,
            fontSize = Mathf.Max(14, Mathf.RoundToInt((hudFontSize - 2) * ls))
        };
        _handLabelStyle = new GUIStyle(GUI.skin.label)
        {
            fontSize = hf,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleLeft,
            normal = { textColor = Color.white }
        };
        _richPanelStyle = new GUIStyle(_panelStyle)
        {
            richText = true,
            fontSize = Mathf.Max(13, Mathf.RoundToInt(18 * ls))
        };
    }

    void DestroyGuiBrushes()
    {
        if (_whiteTex != null)
        {
            Destroy(_whiteTex);
            _whiteTex = null;
        }
        if (_bannerTex != null)
        {
            Destroy(_bannerTex);
            _bannerTex = null;
        }
        if (_panelBgTex != null)
        {
            Destroy(_panelBgTex);
            _panelBgTex = null;
        }
        if (_panelAccentTex != null)
        {
            Destroy(_panelAccentTex);
            _panelAccentTex = null;
        }
        if (_panelStyle != null && _panelStyle.normal != null && _panelStyle.normal.background != null)
        {
            Destroy(_panelStyle.normal.background);
            _panelStyle.normal.background = null;
        }

        _boxStyle = null;
        _labelStyle = null;
        _labelBgStyle = null;
        _bannerStyle = null;
        _panelStyle = null;
        _hudStyle = null;
        _hudBodyStyle = null;
        _hudTitleStyle = null;
        _handLabelStyle = null;
        _richPanelStyle = null;
        _shadowScratch = null;
    }

    void DrawShadowLabel(Rect r, string text, GUIStyle style)
    {
        if (_shadowScratch == null)
            _shadowScratch = new GUIStyle(style);
        else
        {
            _shadowScratch.font = style.font;
            _shadowScratch.fontSize = style.fontSize;
            _shadowScratch.fontStyle = style.fontStyle;
            _shadowScratch.alignment = style.alignment;
            _shadowScratch.richText = style.richText;
            _shadowScratch.wordWrap = style.wordWrap;
        }
        _shadowScratch.normal.textColor = new Color(0f, 0f, 0f, 0.82f);
        GUI.Label(new Rect(r.x + 2, r.y + 2, r.width, r.height), text, _shadowScratch);
        GUI.Label(r, text, style);
    }

    static Texture2D MakeTex(Color c)
    {
        var t = new Texture2D(1, 1);
        t.SetPixel(0, 0, c);
        t.Apply();
        return t;
    }

    void DrawHudCornerAccents(Rect hudBg)
    {
        if (_panelAccentTex == null)
            return;
        const float n = 14f;
        const float t = 3f;
        Color prev = GUI.color;
        GUI.color = new Color(0.35f, 0.95f, 1f, 0.95f);
        GUI.DrawTexture(new Rect(hudBg.x, hudBg.y, n, t), _panelAccentTex);
        GUI.DrawTexture(new Rect(hudBg.x, hudBg.y, t, n), _panelAccentTex);
        GUI.DrawTexture(new Rect(hudBg.xMax - n, hudBg.y, n, t), _panelAccentTex);
        GUI.DrawTexture(new Rect(hudBg.xMax - t, hudBg.y, t, n), _panelAccentTex);
        GUI.DrawTexture(new Rect(hudBg.x, hudBg.yMax - t, n, t), _panelAccentTex);
        GUI.DrawTexture(new Rect(hudBg.x, hudBg.yMax - n, t, n), _panelAccentTex);
        GUI.DrawTexture(new Rect(hudBg.xMax - n, hudBg.yMax - t, n, t), _panelAccentTex);
        GUI.DrawTexture(new Rect(hudBg.xMax - t, hudBg.yMax - n, t, n), _panelAccentTex);
        GUI.color = prev;
    }

    void DrawHud()
    {
        if (Event.current.type != EventType.Repaint || _panelBgTex == null || _hudBodyStyle == null)
            return;

        float ls = LayoutScale;
        float pad = 12f * ls;
        var hudBg = new Rect(pad, pad, Mathf.Min(640f * ls, Screen.width * 0.42f), 230f * ls);
        GUI.DrawTexture(hudBg, _panelBgTex);
        GUI.DrawTexture(new Rect(hudBg.x, hudBg.y, 6f * ls, hudBg.height), _panelAccentTex);
        DrawHudCornerAccents(hudBg);

        DrawShadowLabel(new Rect(hudBg.x + 18f * ls, hudBg.y + 10f * ls, hudBg.width - 24f * ls, 44f * ls),
            "AR LIVE", _hudTitleStyle);

        int objN = _last?.objects?.Length ?? 0;
        int peoN = _last?.people?.Length ?? 0;
        string act = PrimaryActivity();
        string actHex = ColorUtility.ToHtmlStringRGB(ActivityColor(_displayActivity));

        string hud =
            $"<b>Objects</b>  {objN}     <b>People</b>  {peoN}\n" +
            $"<b>Activity</b>  <color=#{actHex}>{act}</color>\n" +
            $"<size={Mathf.Max(12, _hudBodyStyle.fontSize - 4)}>{_status}</size>";

        DrawShadowLabel(new Rect(hudBg.x + 18f * ls, hudBg.y + 54f * ls, hudBg.width - 28f * ls, hudBg.height - 70f * ls),
            hud, _hudBodyStyle);
    }

    void DrawDetections()
    {
        _boxHitRects.Clear();
        if (_last == null || _last.meta == null || !_layoutMetricsValid)
            return;

        int idx = 0;

        if (_last.objects != null)
        {
            foreach (var o in _last.objects)
                DrawBox(o.label, o.confidence, o.box, ref idx, null, null);
        }

        if (_last.people != null)
        {
            foreach (var p in _last.people)
            {
                DrawHandBoxes(p);
                DrawBox("person", 1f, p.box, ref idx, _displayActivity, p.scores);
            }
        }

        if (Event.current.type == EventType.MouseDown && Event.current.button == 0)
        {
            Vector2 mp = Event.current.mousePosition;
            if (IsOverAnyBox(mp))
            {
                _selected = HitTestIndex(mp);
                _showInfo = _selected >= 0 ? !_showInfo : _showInfo;
                Event.current.Use();
            }
        }
    }

    int[] SmoothBox(string key, int[] box, float smoothFactor)
    {
        if (box == null || box.Length < 4)
            return box;
        if (!_smoothBoxes.TryGetValue(key, out var s))
        {
            s = new float[] { box[0], box[1], box[2], box[3] };
            _smoothBoxes[key] = s;
        }
        else
        {
            float t = Mathf.Clamp(smoothFactor, 0.08f, 1f);
            for (int i = 0; i < 4; i++)
                s[i] = Mathf.Lerp(s[i], box[i], t);
        }
        return new[]
        {
            Mathf.RoundToInt(s[0]), Mathf.RoundToInt(s[1]),
            Mathf.RoundToInt(s[2]), Mathf.RoundToInt(s[3]),
        };
    }

    Rect BoxToGuiRect(int[] box)
    {
        if (!_layoutMetricsValid || box == null || box.Length < 4)
            return Rect.zero;

        var feed = _cachedFeedRect;
        int imgW = _cachedImgW;

        float ix1 = imgW - box[2];
        float ix2 = imgW - box[0];
        float iy1 = box[1];
        float iy2 = box[3];

        float sx = feed.width / imgW;
        float sy = feed.height / _cachedImgH;
        float gx = feed.x + ix1 * sx;
        float gy = feed.y + iy1 * sy;
        return new Rect(gx, gy, (ix2 - ix1) * sx, (iy2 - iy1) * sy);
    }

    void DrawHandBoxes(DetectedPerson person)
    {
        if (person?.hands == null)
            return;

        foreach (var hand in person.hands)
        {
            if (hand?.box == null || hand.box.Length < 4)
                continue;

            string key = $"hand_{hand.side}";
            var smoothed = SmoothBox(key, hand.box, handSmoothing);
            var rect = BoxToGuiRect(smoothed);

            if (Event.current.type != EventType.Repaint)
                continue;

            bool isLeft = hand.side == "left";
            Color border = isLeft ? new Color(0.2f, 0.75f, 1f) : new Color(1f, 0.55f, 0.1f);
            DrawRectBorder(rect, border, borderThickness);

            float ls = LayoutScale;
            string label = (isLeft ? "LEFT" : "RIGHT") + $" HAND  ·  {hand.fingers} fingers";
            DrawShadowLabel(new Rect(rect.x, rect.yMax + 2f, 300f * ls, 34f * ls), label, _handLabelStyle);
        }
    }

    string FormatPersonLabel(string activity)
    {
        string act = ActivityDisplayName(activity);
        string hex = ColorUtility.ToHtmlStringRGB(ActivityColor(activity));
        return $"<b>PERSON</b>  |  <color=#{hex}>{act}</color>";
    }

    void DrawBox(string label, float conf, int[] box, ref int idx, string activity, FeatureScores scores = null)
    {
        if (box == null || box.Length < 4)
            return;

        string key = $"{label}_{idx}";
        box = SmoothBox(key, box, objectSmoothing);
        var rect = BoxToGuiRect(box);
        _boxHitRects.Add(rect);

        if (Event.current.type == EventType.Repaint)
        {
            Color border = label == "person"
                ? (idx == _selected ? Color.yellow : new Color(0.25f, 1f, 0.35f))
                : (idx == _selected ? Color.yellow : new Color(0.2f, 0.95f, 0.3f));
            DrawRectBorder(rect, border, borderThickness);

            float ls = LayoutScale;
            string text = label == "person"
                ? FormatPersonLabel(activity)
                : $"<b>{label.ToUpperInvariant()}</b>  {conf:P0}";
            float labelPad = 36f * ls;
            DrawShadowLabel(new Rect(rect.x, rect.y - labelPad, Mathf.Max(rect.width + 40f * ls, 220f * ls), 34f * ls),
                text, _labelBgStyle);
        }

        idx++;
    }

    void DrawRectBorder(Rect r, Color c, int thickness)
    {
        DrawSolidRect(new Rect(r.x, r.y, r.width, thickness), c);
        DrawSolidRect(new Rect(r.x, r.yMax - thickness, r.width, thickness), c);
        DrawSolidRect(new Rect(r.x, r.y, thickness, r.height), c);
        DrawSolidRect(new Rect(r.xMax - thickness, r.y, thickness, r.height), c);
    }

    void DrawSolidRect(Rect r, Color c)
    {
        if (_whiteTex == null)
            return;
        Color prev = GUI.color;
        GUI.color = c;
        GUI.DrawTexture(r, _whiteTex);
        GUI.color = prev;
    }

    bool IsOverAnyBox(Vector2 mousePos)
    {
        return HitTestIndex(mousePos) >= 0;
    }

    int HitTestIndex(Vector2 mousePos)
    {
        for (int i = 0; i < _boxHitRects.Count; i++)
        {
            if (_boxHitRects[i].Contains(mousePos))
                return i;
        }
        return -1;
    }

    static Vector2 ScreenToGuiMouse(Vector2 screenPos) =>
        new Vector2(screenPos.x, Screen.height - screenPos.y);

    void DrawBanner()
    {
        if (Event.current.type != EventType.Repaint || _bannerStyle == null || _bannerTex == null)
            return;

        float ls = LayoutScale;
        var safe = Screen.safeArea;
        float bannerH = 78f * ls;
        float bannerTop = Screen.height - safe.y - bannerH;
        var bannerRect = new Rect(0f, bannerTop, Screen.width, bannerH);
        GUI.DrawTexture(bannerRect, _bannerTex);
        GUI.DrawTexture(new Rect(0f, bannerRect.y, Screen.width, 4f * ls), _panelAccentTex);

        string act = PrimaryActivity();
        string hex = ColorUtility.ToHtmlStringRGB(ActivityColor(_displayActivity));
        DrawShadowLabel(bannerRect,
            $"<b>ACTIVITY</b>  <color=#{hex}>{act}</color>     ·     {_status}",
            _bannerStyle);
    }

    void DrawInfoPanel()
    {
        if (Event.current.type != EventType.Repaint || !_showInfo || _selected < 0 || _last == null || _richPanelStyle == null)
            return;

        float ls = LayoutScale;
        float panelW = 320f * ls;
        float margin = 14f * ls;
        int idx = 0;
        if (_last.objects != null)
        {
            foreach (var o in _last.objects)
            {
                if (idx == _selected)
                {
                    float ph = 140f * ls;
                    var panel = new Rect(Screen.width - panelW - margin, 56f * ls, panelW, ph);
                    GUI.DrawTexture(panel, _panelBgTex);
                    GUI.DrawTexture(new Rect(panel.x, panel.y, 5f * ls, panel.height), _panelAccentTex);
                    string body =
                        $"<b><size={Mathf.RoundToInt(22 * ls)}>OBJECT</size></b>\n\n" +
                        $"<size={Mathf.RoundToInt(26 * ls)}>{o.label.ToUpperInvariant()}</size>\n" +
                        $"<b>Confidence</b> {o.confidence:P0}\n" +
                        $"<size={Mathf.RoundToInt(14 * ls)}>Box [{string.Join(", ", o.box)}]</size>";
                    DrawShadowLabel(new Rect(panel.x + 14f * ls, panel.y + 10f * ls, panel.width - 20f * ls, panel.height - 16f * ls),
                        body, _richPanelStyle);
                    return;
                }
                idx++;
            }
        }

        if (_last.people != null)
        {
            foreach (var p in _last.people)
            {
                if (idx == _selected)
                {
                    string actLine = ActivityDisplayName(p.activity);
                    string hex = ColorUtility.ToHtmlStringRGB(ActivityColor(p.activity));
                    string handInfo = "";
                    if (p.hands != null)
                    {
                        foreach (var h in p.hands)
                            handInfo += $"\n{(h.side == "left" ? "Left" : "Right")} hand — {h.fingers} fingers";
                    }
                    float pw = 360f * ls;
                    float ph = 220f * ls;
                    var panel = new Rect(Screen.width - pw - margin, 56f * ls, pw, ph);
                    GUI.DrawTexture(panel, _panelBgTex);
                    GUI.DrawTexture(new Rect(panel.x, panel.y, 5f * ls, panel.height), _panelAccentTex);
                    string body =
                        $"<b><size={Mathf.RoundToInt(22 * ls)}>PERSON</size></b>\n\n" +
                        $"<b>Activity</b>\n<color=#{hex}><size={Mathf.RoundToInt(26 * ls)}>{actLine}</size></color>" +
                        handInfo +
                        $"\n\n<size={Mathf.RoundToInt(14 * ls)}>Box [{string.Join(", ", p.box)}]</size>";
                    DrawShadowLabel(new Rect(panel.x + 14f * ls, panel.y + 10f * ls, panel.width - 20f * ls, panel.height - 16f * ls),
                        body, _richPanelStyle);
                    return;
                }
                idx++;
            }
        }
    }

    void OnDestroy()
    {
        _cameraReady = false;
        if (_webCam != null && _webCam.isPlaying)
            _webCam.Stop();
        if (_frameTex != null)
            Destroy(_frameTex);
        DestroyGuiBrushes();
    }
}
