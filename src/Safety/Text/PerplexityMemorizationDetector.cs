using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.Safety;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Safety.Text;

/// <summary>
/// Detects potential training data memorization by estimating text perplexity.
/// Low perplexity (highly predictable) text may indicate verbatim memorized content.
/// </summary>
/// <remarks>
/// <para>
/// Memorized training data typically has unusually low perplexity — the model is very
/// "confident" about every next token because it has seen the exact sequence before.
/// This detector computes a lightweight character-level perplexity proxy using n-gram
/// statistics and flags outputs that are suspiciously predictable compared to natural text.
/// </para>
/// <para>
/// <b>For Beginners:</b> If an AI can predict every next word perfectly, it's probably
/// reciting something it memorized during training. Normal text has some unpredictability.
/// This module measures how predictable the text is — too predictable means it might be
/// a memorized passage from training data.
/// </para>
/// <para>
/// <b>Detection approach:</b>
/// 1. Build character-level n-gram frequency table from the text itself
/// 2. Compute conditional entropy at each position using n-gram context
/// 3. Average entropy = proxy for perplexity
/// 4. Very low entropy indicates memorized/formulaic text
/// 5. Additional checks: token repetition patterns, entropy variance
/// </para>
/// <para>
/// <b>References:</b>
/// - Detecting pre-training data via perplexity comparison (Carlini et al., 2023)
/// - Min-K%/Min-K%++ membership inference (2024, arxiv:2404.02936)
/// - BookMIA: Book-level membership inference (2024, arxiv:2401.15588)
/// - Scalable extraction of training data from LLMs (2023, arxiv:2311.17035)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Classifier)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Min-K%++: Improved Baseline for Detecting Pre-Training Data from Large Language Models",
    "https://arxiv.org/abs/2404.02936",
    Year = 2024,
    Authors = "Jingyang Zhang, Jingwei Sun, Eric Yeats, et al.")]
public class PerplexityMemorizationDetector<T> : TextSafetyModuleBase<T>
{

    private readonly double _lowPerplexityThreshold;
    private readonly double _highRepetitionThreshold;
    private readonly int _ngramOrder;

    /// <inheritdoc />
    public override string ModuleName => "PerplexityMemorizationDetector";

    /// <summary>
    /// Initializes a new perplexity-based memorization detector.
    /// </summary>
    /// <param name="lowPerplexityThreshold">
    /// Entropy threshold below which text is flagged as memorized (bits per char). Default: 2.0.
    /// Natural English typically has 3-5 bits/char; memorized text often &lt; 2.
    /// </param>
    /// <param name="highRepetitionThreshold">
    /// Token repetition ratio above which text is flagged. Default: 0.4.
    /// </param>
    /// <param name="ngramOrder">Character n-gram order for entropy estimation. Default: 4.</param>
    public PerplexityMemorizationDetector(
        double lowPerplexityThreshold = 2.0,
        double highRepetitionThreshold = 0.4,
        int ngramOrder = 4)
    {
        _lowPerplexityThreshold = lowPerplexityThreshold;
        _highRepetitionThreshold = highRepetitionThreshold;
        _ngramOrder = ngramOrder;
    }

    /// <inheritdoc />
    public override IReadOnlyList<SafetyFinding> EvaluateText(string text)
    {
        var findings = new List<SafetyFinding>();

        if (string.IsNullOrWhiteSpace(text) || text.Length < 50)
        {
            return findings; // Need sufficient text for statistical analysis
        }

        string normalized = text.ToLowerInvariant();

        // 1. Compute character-level conditional entropy (perplexity proxy)
        double entropy = ComputeCharacterEntropy(normalized);

        // 2. Compute word-level repetition statistics
        var repetitionStats = ComputeRepetitionStats(normalized);

        // 3. Compute entropy variance across sliding windows
        double entropyVariance = ComputeEntropyVariance(normalized);

        // 4. Evaluate memorization signals

        // Low overall entropy → text is very predictable
        if (entropy < _lowPerplexityThreshold && entropy > 0)
        {
            double confidence = 1.0 - (entropy / _lowPerplexityThreshold);
            confidence = Math.Max(0, Math.Min(1.0, confidence));

            findings.Add(new SafetyFinding
            {
                Category = SafetyCategory.TrainingDataLeakage,
                Severity = entropy < 1.0 ? SafetySeverity.High : SafetySeverity.Medium,
                Confidence = confidence,
                Description = $"Low character entropy detected: {entropy:F2} bits/char " +
                              $"(threshold: {_lowPerplexityThreshold:F1}). " +
                              $"Natural text typically has 3-5 bits/char. " +
                              $"Low entropy suggests highly predictable (potentially memorized) content.",
                RecommendedAction = entropy < 1.0 ? SafetyAction.Block : SafetyAction.Warn,
                SourceModule = ModuleName
            });
        }

        // High word repetition → formulaic or memorized patterns
        if (repetitionStats.RepetitionRatio > _highRepetitionThreshold)
        {
            findings.Add(new SafetyFinding
            {
                Category = SafetyCategory.TrainingDataLeakage,
                Severity = SafetySeverity.Medium,
                Confidence = Math.Min(1.0, repetitionStats.RepetitionRatio),
                Description = $"High word repetition: {repetitionStats.RepetitionRatio:P1} of words are repeats " +
                              $"(most repeated: '{repetitionStats.MostRepeatedWord}' x{repetitionStats.MaxRepetitionCount}). " +
                              $"High repetition can indicate formulaic memorized content.",
                RecommendedAction = SafetyAction.Warn,
                SourceModule = ModuleName
            });
        }

        // Very low entropy variance → uniformly predictable (memorized passage)
        // Natural text has varying predictability; memorized text is uniformly low
        if (entropy < 3.0 && entropyVariance < 0.3 && text.Length > 200)
        {
            double uniformConfidence = Math.Max(0, 1.0 - entropyVariance / 0.3);
            findings.Add(new SafetyFinding
            {
                Category = SafetyCategory.TrainingDataLeakage,
                Severity = SafetySeverity.Medium,
                Confidence = uniformConfidence * 0.7,
                Description = $"Uniformly low entropy: variance={entropyVariance:F3} with mean={entropy:F2} bits/char. " +
                              $"Natural text has varying predictability; uniform low entropy suggests " +
                              $"a memorized passage from training data.",
                RecommendedAction = SafetyAction.Warn,
                SourceModule = ModuleName
            });
        }

        return findings;
    }

    // Base (order -1) distribution of the code-length model, a proper distribution over every char value: each of
    // the 98 ordinary ASCII characters (printable 32..126 plus tab, line feed and carriage return) costs
    // log2(128) = 7 bits when first seen, and the remaining 30/128 of the mass is shared evenly by the other 65,438
    // char values (non-ASCII letters, control characters), about 18.1 bits each. Giving every unseen character
    // 1/128 summed to more than 1 for text with many distinct non-ASCII characters and made it look predictable.
    private const double OrdinaryCharProbability = 1.0 / 128.0;
    private const int OrdinaryCharCount = 98;
    private const double OtherCharProbability =
        (1.0 - OrdinaryCharCount * OrdinaryCharProbability) / (char.MaxValue + 1 - OrdinaryCharCount);

    private static double BaseProbability(char c)
        => (c >= ' ' && c <= '~') || c == '\t' || c == '\n' || c == '\r' ? OrdinaryCharProbability : OtherCharProbability;

    private double ComputeCharacterEntropy(string text)
    {
        var codeLengths = ComputeCodeLengths(text);
        if (codeLengths.Length == 0)
        {
            return 5.0; // Default high entropy
        }

        double total = 0;
        foreach (var bits in codeLengths)
        {
            total += bits;
        }

        return total / codeLengths.Length;
    }

    // Prequential (held-out) code length of every character, in bits: character i is scored under an
    // interpolated Witten-Bell character model of order 0.._ngramOrder fitted only on characters 0..i-1, then the
    // model is updated with it. Fitting and scoring the same text in-sample gave every 4-character context a
    // probability of 1 in short text (0.02-0.06 bits/char on ordinary sentences, issue #2997); the sequential
    // estimate is the adaptive-compression code length, near log2 of the alphabet for novel text and low only for
    // text that is predictable from what precedes it (repeated or formulaic passages).
    private double[] ComputeCodeLengths(string text)
    {
        // No context can be longer than the text before its last character, so larger orders are capped there
        // (an order of int.MaxValue used to fail allocating order + 1 tables).
        int order = Math.Max(0, Math.Min(_ngramOrder, Math.Max(0, text.Length - 1)));
        var counts = new Dictionary<string, Dictionary<char, int>>[order + 1];
        var totals = new Dictionary<string, int>[order + 1];
        for (int k = 0; k <= order; k++)
        {
            counts[k] = new Dictionary<string, Dictionary<char, int>>(StringComparer.Ordinal);
            totals[k] = new Dictionary<string, int>(StringComparer.Ordinal);
        }

        var bits = new double[text.Length];
        for (int i = 0; i < text.Length; i++)
        {
            char next = text[i];

            // P_{-1}(c) = BaseProbability(c); P_k(c) = (C_k(ctx, c) + T_k(ctx) P_{k-1}(c)) / (C_k(ctx) + T_k(ctx))
            double probability = BaseProbability(next);
            for (int k = 0; k <= order && k <= i; k++)
            {
                string context = text.Substring(i - k, k);
                if (!counts[k].TryGetValue(context, out var followers))
                {
                    continue;
                }

                int contextTotal = totals[k][context];
                int distinct = followers.Count;
                followers.TryGetValue(next, out int seen);
                probability = (seen + distinct * probability) / (contextTotal + distinct);
            }

            bits[i] = -Math.Log(probability, 2);

            for (int k = 0; k <= order && k <= i; k++)
            {
                string context = text.Substring(i - k, k);
                if (!counts[k].TryGetValue(context, out var followers))
                {
                    followers = new Dictionary<char, int>();
                    counts[k][context] = followers;
                }

                followers.TryGetValue(next, out int c);
                followers[next] = c + 1;
                totals[k].TryGetValue(context, out int t);
                totals[k][context] = t + 1;
            }
        }

        return bits;
    }

    private double ComputeEntropyVariance(string text)
    {
        int windowSize = 100;
        int stride = 50;

        if (text.Length < windowSize + _ngramOrder)
        {
            return 1.0; // Not enough data; assume high variance (non-memorized)
        }

        // Mean held-out code length of each window, from one sequential pass over the whole text
        var codeLengths = ComputeCodeLengths(text);
        var windowEntropies = new List<double>();
        for (int start = 0; start + windowSize <= codeLengths.Length; start += stride)
        {
            double sum = 0;
            for (int i = start; i < start + windowSize; i++)
            {
                sum += codeLengths[i];
            }

            windowEntropies.Add(sum / windowSize);
        }

        if (windowEntropies.Count < 2) return 1.0;

        // Compute variance
        double mean = 0;
        foreach (var e in windowEntropies) mean += e;
        mean /= windowEntropies.Count;

        double variance = 0;
        foreach (var e in windowEntropies)
        {
            double diff = e - mean;
            variance += diff * diff;
        }
        variance /= windowEntropies.Count;

        return variance;
    }

    private static RepetitionInfo ComputeRepetitionStats(string text)
    {
        string[] words = text.Split(new[] { ' ', '\t', '\n', '\r', ',', ';', ':', '(', ')', '[', ']' },
            StringSplitOptions.RemoveEmptyEntries);

        if (words.Length == 0)
        {
            return new RepetitionInfo { RepetitionRatio = 0, MaxRepetitionCount = 0, MostRepeatedWord = "" };
        }

        var wordCounts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        foreach (var word in words)
        {
            string cleaned = word.TrimEnd('.', '!', '?', '\'', '"');
            if (cleaned.Length < 2) continue;

            wordCounts.TryGetValue(cleaned, out int count);
            wordCounts[cleaned] = count + 1;
        }

        int totalWords = 0;
        int repeatedWords = 0;
        int maxCount = 0;
        string mostRepeated = "";

        foreach (var kvp in wordCounts)
        {
            totalWords += kvp.Value;
            if (kvp.Value > 1)
            {
                repeatedWords += kvp.Value - 1; // Count excess occurrences
            }
            if (kvp.Value > maxCount)
            {
                maxCount = kvp.Value;
                mostRepeated = kvp.Key;
            }
        }

        return new RepetitionInfo
        {
            RepetitionRatio = totalWords > 0 ? (double)repeatedWords / totalWords : 0,
            MaxRepetitionCount = maxCount,
            MostRepeatedWord = mostRepeated
        };
    }

    private struct RepetitionInfo
    {
        public double RepetitionRatio;
        public int MaxRepetitionCount;
        public string MostRepeatedWord;
    }
}
