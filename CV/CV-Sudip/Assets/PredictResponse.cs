using System;

[Serializable]
public class PredictResponse
{
    public DetectedObject[] objects;
    public DetectedPerson[] people;
    public ResponseMeta meta;
}

[Serializable]
public class DetectedObject
{
    public string label;
    public float confidence;
    public int[] box;
}

[Serializable]
public class HandDetection
{
    public string side;
    public int[] box;
    public int fingers;
}

[Serializable]
public class DetectedPerson
{
    public int[] box;
    public string activity;
    public FeatureScores scores;
    public HandDetection[] hands;
}

[Serializable]
public class FeatureScores
{
    public string hand;
    public int fingers_left;
    public int fingers_right;
}

[Serializable]
public class ResponseMeta
{
    public int width;
    public int height;
    public float latency_ms;
}
