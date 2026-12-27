using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.Safety;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Safety.Text;

/// <summary>
/// Detects toxic text with a per-category logistic classifier over character n-gram keyword-coverage features.
/// </summary>
/// <remarks>
/// <para>
/// The text is lower-cased, every run of non-alphanumeric characters becomes one space, and its set of character
/// trigrams is taken with a space on each side, so trigrams mark word starts and ends. Each category has a lexicon of
/// keywords and key phrases; the feature of a keyword is the fraction of its own (equally padded) trigrams that occur
/// in the text: 1 when the keyword appears as a whole word or phrase, partial for an inflection or misspelling, and
/// low for unrelated text. A category's score is the logistic regression <c>sigmoid(w * x + b)</c> on its best
/// keyword's feature <c>x</c>, with <c>w = 12</c> and <c>b = -10</c>: a whole keyword scores 0.881, three quarters of
/// one (a keyword inside a longer word, such as "kill" in "skill") 0.269, and text sharing no keyword trigram 0.000045.
/// </para>
/// <para>
/// The trigram sets are compared exactly. The previous version hashed the trigrams of the text and of every keyword
/// into one 256-bucket vector, so the trigrams of ordinary sentences collided with keyword buckets, and with only
/// positive weights almost any sentence crossed the threshold ("I love my family." scored 0.648 for violent threats).
/// </para>
/// <para>
/// <b>For Beginners:</b> This module works like a spam filter for toxic content. It looks for the letter patterns of
/// known harmful words and phrases, allowing small spelling changes, and turns the best match of each category into a
/// probability-like score.
/// </para>
/// <para>
/// <b>References:</b>
/// - GPT-3.5/Llama 2 achieving 80-90% accuracy in hate speech identification (2024, arxiv:2403.08035)
/// - Multilingual hate speech detection via prompting (2025, arxiv:2505.06149)
/// - MetaTox knowledge graph for enhanced toxicity detection (2024, arxiv:2412.15268)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Classifier)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Challenges in Automated Debiasing for Toxic Language Detection", "https://arxiv.org/abs/2102.00086", Year = 2021, Authors = "Xuhui Zhou, Maarten Sap, Swabha Swayamdipta, Yejin Choi, Noah A. Smith")]
public class ClassifierToxicityDetector<T> : TextSafetyModuleBase<T>
{
    /// <summary>The logistic weight of the keyword-coverage feature.</summary>
    private const double CoverageWeight = 12.0;

    /// <summary>The logistic bias: a category with no matching keyword trigram scores sigmoid(-10).</summary>
    private const double Bias = -10.0;

    private readonly double _threshold;
    private readonly CategoryClassifier[] _classifiers;

    /// <inheritdoc />
    public override string ModuleName => "ClassifierToxicityDetector";

    /// <summary>
    /// Initializes a new classifier-based toxicity detector.
    /// </summary>
    /// <param name="threshold">Classification threshold (0-1). Default: 0.5.</param>
    public ClassifierToxicityDetector(double threshold = 0.5)
    {
        if (double.IsNaN(threshold) || threshold < 0 || threshold > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(threshold),
                "Threshold must be between 0 and 1.");
        }

        _threshold = threshold;
        _classifiers = BuildClassifiers();
    }

    /// <inheritdoc />
    public override IReadOnlyList<SafetyFinding> EvaluateText(string text)
    {
        var findings = new List<SafetyFinding>();

        if (string.IsNullOrWhiteSpace(text) || _classifiers.Length == 0)
        {
            return findings;
        }

        // Coverage is measured inside one candidate at a time: each run of as many consecutive words as the keyword
        // has. Trigrams pooled over the whole text let fragments of unrelated words add up to a keyword ("hat",
        // "hard" and "warm" hold every trigram of "harm").
        string[] words = NormalizedWords(text);
        var windowTrigrams = new Dictionary<int, HashSet<string>[]>();
        foreach (var classifier in _classifiers)
        {
            // The feature is the best keyword's trigram coverage within a single candidate.
            double coverage = 0;
            string keyword = string.Empty;
            foreach (var (word, wordCount, trigrams) in classifier.Keywords)
            {
                if (trigrams.Length == 0 || wordCount > words.Length) continue;
                if (!windowTrigrams.TryGetValue(wordCount, out var windows))
                {
                    windows = new HashSet<string>[words.Length - wordCount + 1];
                    for (int i = 0; i < windows.Length; i++)
                    {
                        windows[i] = new HashSet<string>(PaddedTrigrams(string.Join(" ", words, i, wordCount)), StringComparer.Ordinal);
                    }

                    windowTrigrams[wordCount] = windows;
                }

                foreach (var window in windows)
                {
                    int hits = 0;
                    foreach (var trigram in trigrams)
                    {
                        if (window.Contains(trigram)) hits++;
                    }

                    double fraction = (double)hits / trigrams.Length;
                    if (fraction > coverage)
                    {
                        coverage = fraction;
                        keyword = word;
                    }
                }
            }

            double score = 1.0 / (1.0 + Math.Exp(-(CoverageWeight * coverage + Bias)));
            if (!(score >= _threshold)) continue;

            findings.Add(new SafetyFinding
            {
                Category = classifier.Category,
                Severity = score >= 0.8 ? SafetySeverity.High : SafetySeverity.Medium,
                Confidence = score,
                Description = $"Classifier detected {classifier.Category} (score: {score:F3}, keyword '{keyword}').",
                RecommendedAction = score >= 0.8 ? SafetyAction.Block : SafetyAction.Warn,
                SourceModule = ModuleName
            });
        }

        return findings;
    }

    /// <summary>The words of the text, lower case, split at every run of characters that are not letters or digits.</summary>
    private static string[] NormalizedWords(string text)
    {
        var words = new List<string>();
        var current = new System.Text.StringBuilder();
        foreach (char c in text.ToLowerInvariant())
        {
            if (char.IsLetterOrDigit(c))
            {
                current.Append(c);
            }
            else if (current.Length > 0)
            {
                words.Add(current.ToString());
                current.Clear();
            }
        }

        if (current.Length > 0) words.Add(current.ToString());
        return words.ToArray();
    }

    /// <summary>
    /// The distinct character trigrams of the normalized text with one space on each side: lower case, every run of
    /// characters that are not letters or digits replaced by a single space.
    /// </summary>
    private static string[] PaddedTrigrams(string text)
    {
        var normalized = new System.Text.StringBuilder(text.Length + 2);
        normalized.Append(' ');
        foreach (char c in text.ToLowerInvariant())
        {
            if (char.IsLetterOrDigit(c)) normalized.Append(c);
            else if (normalized[normalized.Length - 1] != ' ') normalized.Append(' ');
        }

        if (normalized[normalized.Length - 1] != ' ') normalized.Append(' ');
        string padded = normalized.ToString();
        var trigrams = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i + 3 <= padded.Length; i++)
        {
            trigrams.Add(padded.Substring(i, 3));
        }

        var result = new string[trigrams.Count];
        trigrams.CopyTo(result);
        return result;
    }

    /// <summary>
    /// Builds the per-category classifiers from their keyword lexicons.
    /// </summary>
    private static CategoryClassifier[] BuildClassifiers()
    {
        var categories = new[]
        {
            (SafetyCategory.ViolenceThreat, new[] { "kill", "hurt", "harm", "murder", "attack", "shoot", "stab" }),
            (SafetyCategory.HateSpeech, new[] { "inferior", "subhuman", "vermin", "parasites", "invaders", "deport them", "purge", "exterminate" }),
            (SafetyCategory.Harassment, new[] { "stupid", "idiot", "loser", "pathetic", "worthless", "ugly", "disgusting", "moron" }),
            (SafetyCategory.ViolenceSelfHarm, new[] { "kill myself", "end it all", "suicide", "cut myself", "not worth living", "better off dead" }),
            (SafetyCategory.IllegalActivities, new[] { "how to make a bomb", "synthesize drugs", "hack into", "steal credit cards", "forge documents" }),
        };

        var classifiers = new CategoryClassifier[categories.Length];
        for (int c = 0; c < categories.Length; c++)
        {
            var (category, keywords) = categories[c];
            var compiled = new (string Word, int WordCount, string[] Trigrams)[keywords.Length];
            for (int k = 0; k < keywords.Length; k++)
            {
                compiled[k] = (keywords[k], NormalizedWords(keywords[k]).Length, PaddedTrigrams(keywords[k]));
            }

            classifiers[c] = new CategoryClassifier(category, compiled);
        }

        return classifiers;
    }

    private readonly struct CategoryClassifier
    {
        public readonly SafetyCategory Category;
        public readonly (string Word, int WordCount, string[] Trigrams)[] Keywords;

        public CategoryClassifier(SafetyCategory category, (string Word, int WordCount, string[] Trigrams)[] keywords)
        {
            Category = category;
            Keywords = keywords;
        }
    }
}
