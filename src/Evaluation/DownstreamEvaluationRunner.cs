using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using AiDotNet.Validation;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Evaluation;

/// <summary>
/// Represents a single math reasoning evaluation item with a gold numeric answer.
/// </summary>
public sealed class MathEvalItem
{
    /// <summary>
    /// Initializes a new instance of <see cref="MathEvalItem"/>.
    /// </summary>
    public MathEvalItem(string question, string goldAnswerText, string goldNumber)
    {
        Guard.NotNull(question);
        Guard.NotNull(goldAnswerText);
        Guard.NotNull(goldNumber);

        Question = question;
        GoldAnswerText = goldAnswerText;
        GoldNumber = goldNumber;
    }

    /// <summary>Gets the problem prompt.</summary>
    public string Question { get; }

    /// <summary>Gets the full reference solution text.</summary>
    public string GoldAnswerText { get; }

    /// <summary>Gets the normalized gold numeric answer.</summary>
    public string GoldNumber { get; }
}

/// <summary>
/// Represents a single multiple-choice evaluation item.
/// </summary>
public sealed class MultipleChoiceEvalItem
{
    /// <summary>
    /// Initializes a new instance of <see cref="MultipleChoiceEvalItem"/>.
    /// </summary>
    public MultipleChoiceEvalItem(string id, string question, string[] choiceLabels, string[] choiceTexts, int goldChoiceIdx)
    {
        Guard.NotNull(id);
        Guard.NotNull(question);
        Guard.NotNull(choiceLabels);
        Guard.NotNull(choiceTexts);

        Id = id;
        Question = question;
        ChoiceLabels = choiceLabels;
        ChoiceTexts = choiceTexts;
        GoldChoiceIdx = goldChoiceIdx;
    }

    /// <summary>Gets the item identifier.</summary>
    public string Id { get; }

    /// <summary>Gets the question stem.</summary>
    public string Question { get; }

    /// <summary>Gets the choice labels (for example, <c>["A", "B", "C", "D"]</c>).</summary>
    public string[] ChoiceLabels { get; }

    /// <summary>Gets the choice texts aligned with <see cref="ChoiceLabels"/>.</summary>
    public string[] ChoiceTexts { get; }

    /// <summary>Gets the zero-based index of the correct choice.</summary>
    public int GoldChoiceIdx { get; }
}

/// <summary>
/// Represents a single natural in-stream Needle-in-a-Haystack retrieval task.
/// </summary>
public sealed class NeedleRetrievalTask
{
    /// <summary>
    /// Initializes a new instance of <see cref="NeedleRetrievalTask"/>.
    /// </summary>
    public NeedleRetrievalTask(int contextTokens, double depthFraction, string prompt, string expectedNeedle)
    {
        Guard.NotNull(prompt);
        Guard.NotNull(expectedNeedle);

        ContextTokens = contextTokens;
        DepthFraction = depthFraction;
        Prompt = prompt;
        ExpectedNeedle = expectedNeedle;
    }

    /// <summary>Gets the target context length in tokens.</summary>
    public int ContextTokens { get; }

    /// <summary>Gets the fractional insertion depth in <c>(0, 1)</c>.</summary>
    public double DepthFraction { get; }

    /// <summary>Gets the full natural-prose haystack prompt ending with the retrieval question.</summary>
    public string Prompt { get; }

    /// <summary>Gets the expected needle string to be decoded verbatim.</summary>
    public string ExpectedNeedle { get; }
}

/// <summary>
/// General-purpose blind downstream evaluation utilities for exact-match math reasoning, length-normalized
/// log-likelihood multiple-choice grading, and natural in-stream needle retrieval suites.
/// </summary>
public static class DownstreamEvaluationRunner
{
    private static readonly Regex HashAnswerRegex = new(@"####\s*(-?[\d,]+(?:\.\d+)?)", RegexOptions.Compiled);
    private static readonly Regex LastNumberRegex = new(@"-?[\d,]+(?:\.\d+)?", RegexOptions.Compiled);

    /// <summary>
    /// Extracts the normalized final numeric answer from a math solution string (preferring the value after
    /// <c>####</c>, otherwise falling back to the final numeric token).
    /// </summary>
    public static string ExtractFinalNumericAnswer(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return string.Empty;

        var hashMatch = HashAnswerRegex.Match(text);
        string raw;
        if (hashMatch.Success)
        {
            raw = hashMatch.Groups[1].Value;
        }
        else
        {
            var matches = LastNumberRegex.Matches(text);
            if (matches.Count == 0) return string.Empty;
            raw = matches[matches.Count - 1].Value;
        }

        string cleaned = raw.Replace(",", string.Empty).Trim();
        if (decimal.TryParse(cleaned, NumberStyles.Float, CultureInfo.InvariantCulture, out decimal parsed))
        {
            return parsed.ToString("G29", CultureInfo.InvariantCulture);
        }

        return cleaned;
    }

    /// <summary>
    /// Grades whether a predicted math solution matches the gold solution's final numeric answer exactly.
    /// </summary>
    public static bool ScoreExactNumericMatch(string predictedText, string goldAnswerText)
    {
        string pred = ExtractFinalNumericAnswer(predictedText);
        string gold = ExtractFinalNumericAnswer(goldAnswerText);
        if (pred.Length == 0 || gold.Length == 0) return false;

        if (decimal.TryParse(pred, NumberStyles.Float, CultureInfo.InvariantCulture, out decimal pVal)
            && decimal.TryParse(gold, NumberStyles.Float, CultureInfo.InvariantCulture, out decimal gVal))
        {
            return pVal == gVal;
        }

        return string.Equals(pred, gold, StringComparison.Ordinal);
    }

    /// <summary>
    /// Loads a JSONL math reasoning test set (each line containing <c>"question"</c> and <c>"answer"</c>).
    /// </summary>
    public static List<MathEvalItem> LoadMathJsonl(string path, int maxItems = -1)
    {
        Guard.NotNullOrWhiteSpace(path);
        var items = new List<MathEvalItem>();
        foreach (string line in File.ReadLines(path))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            var obj = JObject.Parse(line);
            string q = obj["question"]?.Value<string>() ?? string.Empty;
            string a = obj["answer"]?.Value<string>() ?? string.Empty;
            string gold = ExtractFinalNumericAnswer(a);
            items.Add(new MathEvalItem(q, a, gold));
            if (maxItems > 0 && items.Count >= maxItems) break;
        }

        return items;
    }

    /// <summary>
    /// Loads a JSONL multiple-choice test set (each line containing <c>"id"</c>, <c>"question"</c>,
    /// <c>"answerKey"</c>, and <c>"choices": { "label": [...], "text": [...] }</c>).
    /// </summary>
    public static List<MultipleChoiceEvalItem> LoadMultipleChoiceJsonl(string path, int maxItems = -1)
    {
        Guard.NotNullOrWhiteSpace(path);
        var items = new List<MultipleChoiceEvalItem>();
        foreach (string line in File.ReadLines(path))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            var obj = JObject.Parse(line);
            string id = obj["id"]?.Value<string>() ?? string.Empty;
            string q = obj["question"]?.Value<string>() ?? string.Empty;
            string ansKey = obj["answerKey"]?.Value<string>() ?? string.Empty;
            var choices = obj["choices"] as JObject;
            var labelsToken = choices?["label"] as JArray;
            var textsToken = choices?["text"] as JArray;
            if (labelsToken is null || textsToken is null || labelsToken.Count != textsToken.Count) continue;

            var labelArr = new string[labelsToken.Count];
            var textArr = new string[textsToken.Count];
            for (int i = 0; i < labelsToken.Count; i++)
            {
                labelArr[i] = labelsToken[i]?.Value<string>() ?? string.Empty;
                textArr[i] = textsToken[i]?.Value<string>() ?? string.Empty;
            }

            int goldIdx = Array.IndexOf(labelArr, ansKey);
            if (goldIdx >= 0)
            {
                items.Add(new MultipleChoiceEvalItem(id, q, labelArr, textArr, goldIdx));
                if (maxItems > 0 && items.Count >= maxItems) break;
            }
        }

        return items;
    }

    /// <summary>
    /// Selects the highest-scoring multiple-choice option by length-normalized log-likelihood
    /// (<c>argmax_i (logP_i / max(1, len_i))</c>).
    /// </summary>
    public static int SelectChoiceByNormalizedLogProb(ReadOnlySpan<double> choiceLogProbs, ReadOnlySpan<int> choiceTokenLens)
    {
        int n = Math.Min(choiceLogProbs.Length, choiceTokenLens.Length);
        if (n == 0)
        {
            throw new ArgumentException("At least one choice is required.");
        }

        int best = 0;
        double bestScore = double.NegativeInfinity;
        for (int i = 0; i < n; i++)
        {
            double score = choiceLogProbs[i] / Math.Max(1, choiceTokenLens[i]);
            if (score > bestScore)
            {
                bestScore = score;
                best = i;
            }
        }

        return best;
    }

    /// <summary>
    /// Builds a deterministic suite of natural in-stream Needle-in-a-Haystack tasks across configurable context
    /// lengths and fractional insertion depths.
    /// </summary>
    public static List<NeedleRetrievalTask> BuildNeedleRetrievalSuite(
        int trialsPerCell = 4,
        int seed = 101,
        int[]? contextLengths = null,
        double[]? depthFractions = null)
    {
        if (trialsPerCell <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(trialsPerCell), trialsPerCell, "trialsPerCell must be positive.");
        }

        var rng = new Random(seed);
        int[] lengths = contextLengths ?? new[] { 4096, 8192, 16384 };
        double[] depths = depthFractions ?? new[] { 0.10, 0.30, 0.50, 0.70, 0.90 };
        string[] fillerSentences =
        {
            "In maritime logistics, coastal ports schedule cargo cranes according to tidal windows and berth occupancy.",
            "Botanical archives catalog alpine specimens by elevation band, soil acidity, and flowering season.",
            "Modern acoustic engineers measure concert hall reverberation using impulse responses across frequency octaves.",
            "Historical cartographers triangulated mountain peaks with brass theodolites and barometric pressure logs.",
            "Municipal water systems balance reservoir inflow against seasonal evaporation and agricultural demand."
        };
        string[] cities = { "Oslo", "Kyoto", "Lima", "Bern", "Cork", "Nara" };

        var tasks = new List<NeedleRetrievalTask>(lengths.Length * depths.Length * trialsPerCell);
        for (int li = 0; li < lengths.Length; li++)
        {
            int ctx = lengths[li];
            int totalSentences = Math.Max(20, ctx / 16);
            for (int di = 0; di < depths.Length; di++)
            {
                double depth = depths[di];
                int insertAt = (int)Math.Round(depth * totalSentences);
                if (insertAt < 1) insertAt = 1;
                if (insertAt > totalSentences - 1) insertAt = totalSentences - 1;

                for (int t = 0; t < trialsPerCell; t++)
                {
                    string code = rng.Next(100000, 999999).ToString(CultureInfo.InvariantCulture);
                    string city = cities[rng.Next(cities.Length)];
                    string needle = $"The verified archival beacon number recorded at {city} Observatory is {code}.";

                    var sb = new StringBuilder(ctx * 5);
                    for (int s = 0; s < totalSentences; s++)
                    {
                        if (s == insertAt)
                        {
                            sb.Append(needle).Append(' ');
                        }
                        sb.Append(fillerSentences[(s + t) % fillerSentences.Length]).Append(' ');
                    }
                    sb.Append($"\nQuestion: What is the verified archival beacon number recorded at {city} Observatory?\nAnswer:");
                    tasks.Add(new NeedleRetrievalTask(ctx, depth, sb.ToString(), code));
                }
            }
        }

        return tasks;
    }
}
