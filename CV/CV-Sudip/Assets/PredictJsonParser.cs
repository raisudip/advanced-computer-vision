using System;
using System.Collections.Generic;
using System.Text.RegularExpressions;
using UnityEngine;

public static class PredictJsonParser
{
    static readonly Regex BoxRx = new Regex(
        "\"box\"\\s*:\\s*\\[\\s*(\\d+)\\s*,\\s*(\\d+)\\s*,\\s*(\\d+)\\s*,\\s*(\\d+)\\s*\\]",
        RegexOptions.Compiled);

    static readonly Regex HandRx = new Regex(
        "\"side\"\\s*:\\s*\"(left|right)\"[^\\}]*\"box\"\\s*:\\s*\\[\\s*(\\d+)\\s*,\\s*(\\d+)\\s*,\\s*(\\d+)\\s*,\\s*(\\d+)\\s*\\][^\\}]*\"fingers\"\\s*:\\s*(\\d+)",
        RegexOptions.Compiled | RegexOptions.IgnoreCase);

    public static PredictResponse Parse(string json)
    {
        if (string.IsNullOrEmpty(json))
            return null;

        PredictResponse data;
        try
        {
            data = JsonUtility.FromJson<PredictResponse>(json);
        }
        catch (Exception e)
        {
            Debug.LogWarning($"Predict JSON parse failed: {e.Message}");
            return null;
        }

        if (data == null)
            return null;

        var boxes = new List<int[]>();
        foreach (Match m in BoxRx.Matches(json))
        {
            boxes.Add(new[]
            {
                int.Parse(m.Groups[1].Value),
                int.Parse(m.Groups[2].Value),
                int.Parse(m.Groups[3].Value),
                int.Parse(m.Groups[4].Value),
            });
        }

        int bi = 0;
        if (data.objects != null)
        {
            foreach (var o in data.objects)
            {
                if ((o.box == null || o.box.Length < 4) && bi < boxes.Count)
                    o.box = boxes[bi];
                bi++;
            }
        }

        if (data.people != null)
        {
            foreach (var p in data.people)
            {
                if ((p.box == null || p.box.Length < 4) && bi < boxes.Count)
                    p.box = boxes[bi];
                bi++;
            }
        }

        var hands = new List<HandDetection>();
        foreach (Match m in HandRx.Matches(json))
        {
            hands.Add(new HandDetection
            {
                side = m.Groups[1].Value.ToLower(),
                box = new[]
                {
                    int.Parse(m.Groups[2].Value),
                    int.Parse(m.Groups[3].Value),
                    int.Parse(m.Groups[4].Value),
                    int.Parse(m.Groups[5].Value),
                },
                fingers = int.Parse(m.Groups[6].Value),
            });
        }

        if (data.people != null && data.people.Length > 0 && hands.Count > 0)
        {
            if (data.people[0].hands == null || data.people[0].hands.Length == 0)
                data.people[0].hands = hands.ToArray();
            else
            {
                for (int i = 0; i < data.people[0].hands.Length && i < hands.Count; i++)
                {
                    if (data.people[0].hands[i].box == null || data.people[0].hands[i].box.Length < 4)
                        data.people[0].hands[i].box = hands[i].box;
                }
            }
        }

        return data;
    }
}
