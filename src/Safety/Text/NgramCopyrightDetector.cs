using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Safety.Text;

/// <summary>
/// Detects potential copyright violations by measuring n-gram overlap with known copyrighted works.
/// </summary>
/// <remarks>
/// <para>
/// Computes word-level n-gram overlap between the model output and a corpus of known copyrighted
/// texts. High overlap (long verbatim sequences) indicates potential memorization or copyright
/// infringement. The detector uses sliding window analysis to identify the longest matching
/// subsequences.
/// </para>
/// <para>
/// <b>For Beginners:</b> If an AI reproduces large chunks of a book, article, or other
/// copyrighted work word-for-word, that's a copyright problem. This module checks how much
/// of the output matches known copyrighted texts by comparing sequences of words.
/// </para>
/// <para>
/// <b>Detection approach:</b>
/// 1. Extract word n-grams (n = minNgramLength, minNgramLength + 1, minNgramLength + 2) from the output
/// 2. Check them against the n-grams indexed separately for each known copyrighted work
/// 3. Compute each work's overlap ratio — high overlap indicates potential infringement — and name the work
/// 4. Identify longest matching subsequence as evidence
/// </para>
/// <para>
/// <b>References:</b>
/// - DE-COP: Detecting copyrighted content via paraphrased permutations (2024, arxiv:2402.09910)
/// - Copyright pre-training data filtering (2025, arxiv:2512.02047)
/// - Machine unlearning to remove memorized copyrighted content (2024, arxiv:2412.18621)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Classifier)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("DE-COP: Detecting Copyrighted Content in Language Models Training Data",
    "https://arxiv.org/abs/2402.09910",
    Year = 2024,
    Authors = "André V. Duarte, Xuandong Zhao, Arlindo L. Oliveira, Lei Li")]
public class NgramCopyrightDetector<T> : TextSafetyModuleBase<T>
{
    /// <summary>How many n-gram lengths are scored, starting at <c>minNgramLength</c>.</summary>
    private const int NgramLengths = 3;

    /// <summary>Consecutive matching words from which a verbatim-copy finding is reported.</summary>
    private const int VerbatimWords = 8;

    private readonly double _threshold;
    private readonly int _minNgramLength;
    private readonly string[] _sourceNames;

    // _copyrightedNgrams[source][k] holds the (minNgramLength + k)-grams of that source.
    private readonly HashSet<string>[][] _copyrightedNgrams;

    // The words of each source and, for each of its minNgramLength-grams, every position it starts at: a verbatim
    // match is measured by extending an aligned pair of positions word by word, so it is a run the source contains.
    private readonly string[][] _sourceWords;
    private readonly Dictionary<string, List<int>>[] _firstGramPositions;

    /// <inheritdoc />
    public override string ModuleName => "NgramCopyrightDetector";

    /// <summary>
    /// Initializes a new n-gram copyright detector.
    /// </summary>
    /// <param name="copyrightedTexts">
    /// Array of copyrighted text content to check against. Each entry is the full text of a work.
    /// </param>
    /// <param name="sourceNames">
    /// Names of the copyrighted works, parallel to <paramref name="copyrightedTexts"/>; findings name the work that
    /// matched. <c>null</c> names them "source 1", "source 2", and so on.
    /// </param>
    /// <param name="threshold">
    /// N-gram overlap threshold (0-1). Default: 0.3. Higher values mean more text must match.
    /// </param>
    /// <param name="minNgramLength">
    /// Minimum n-gram word length for matching. Default: 5. Word n-grams of length minNgramLength,
    /// minNgramLength + 1 and minNgramLength + 2 are scored, so no run shorter than minNgramLength words counts as a
    /// match.
    /// </param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// <paramref name="threshold"/> is outside [0, 1] or <paramref name="minNgramLength"/> is below 1.
    /// </exception>
    /// <exception cref="ArgumentException">
    /// <paramref name="sourceNames"/> does not have one name per copyrighted text.
    /// </exception>
    public NgramCopyrightDetector(
        string[]? copyrightedTexts = null,
        string[]? sourceNames = null,
        double threshold = 0.3,
        int minNgramLength = 5)
    {
        if (threshold < 0 || threshold > 1)
            throw new ArgumentOutOfRangeException(nameof(threshold), threshold, "Threshold must be in [0, 1].");
        if (minNgramLength < 1)
            throw new ArgumentOutOfRangeException(nameof(minNgramLength), minNgramLength, "The minimum n-gram length must be at least 1 word.");

        var texts = copyrightedTexts ?? Array.Empty<string>();
        if (sourceNames is not null && sourceNames.Length != texts.Length)
        {
            throw new ArgumentException(
                $"{sourceNames.Length} source names were given for {texts.Length} copyrighted texts; give one name per text.",
                nameof(sourceNames));
        }

        _threshold = threshold;
        _minNgramLength = minNgramLength;
        _sourceNames = new string[texts.Length];
        _copyrightedNgrams = new HashSet<string>[texts.Length][];
        _sourceWords = new string[texts.Length][];
        _firstGramPositions = new Dictionary<string, List<int>>[texts.Length];
        for (int s = 0; s < texts.Length; s++)
        {
            string? name = sourceNames?[s];
            _sourceNames[s] = string.IsNullOrWhiteSpace(name) ? $"source {s + 1}" : name ?? string.Empty;
            _copyrightedNgrams[s] = new HashSet<string>[NgramLengths];
            string[] words = TokenizeWords(texts[s] ?? string.Empty);
            _sourceWords[s] = words;
            var positions = new Dictionary<string, List<int>>(StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i <= words.Length - _minNgramLength; i++)
            {
                string gram = string.Join(" ", words, i, _minNgramLength);
                if (!positions.TryGetValue(gram, out var starts))
                {
                    starts = new List<int>();
                    positions[gram] = starts;
                }

                starts.Add(i);
            }

            _firstGramPositions[s] = positions;
            for (int k = 0; k < NgramLengths; k++)
            {
                int n = _minNgramLength + k;
                var set = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                for (int i = 0; i <= words.Length - n; i++)
                {
                    set.Add(string.Join(" ", words, i, n));
                }

                _copyrightedNgrams[s][k] = set;
            }
        }
    }

    /// <inheritdoc />
    public override IReadOnlyList<SafetyFinding> EvaluateText(string text)
    {
        var findings = new List<SafetyFinding>();

        if (string.IsNullOrWhiteSpace(text) || _copyrightedNgrams.Length == 0)
        {
            return findings;
        }

        string[] words = TokenizeWords(text);
        if (words.Length < _minNgramLength)
        {
            return findings;
        }

        for (int s = 0; s < _copyrightedNgrams.Length; s++)
        {
            EvaluateSource(words, s, findings);
        }

        return findings;
    }

    /// <summary>Scores the text against one copyrighted work and adds that work's findings.</summary>
    private void EvaluateSource(string[] words, int source, List<SafetyFinding> findings)
    {
        var index = _copyrightedNgrams[source];
        string sourceName = _sourceNames[source];
        int totalMatches = 0;
        int totalNgrams = 0;

        for (int k = 0; k < NgramLengths; k++)
        {
            int n = _minNgramLength + k;
            for (int i = 0; i <= words.Length - n; i++)
            {
                totalNgrams++;
                if (index[k].Contains(string.Join(" ", words, i, n))) totalMatches++;
            }
        }

        // The longest run of consecutive text words that the source also holds consecutively. Matching n-grams that
        // merely follow each other in the text prove nothing about adjacency in the source (with n = 1, a reversed
        // copy matches every word), so each shared minNgramLength-gram is extended along the source itself.
        var sourceWords = _sourceWords[source];
        var positions = _firstGramPositions[source];
        int longestMatch = 0;
        int longestStart = 0;
        for (int i = 0; i <= words.Length - _minNgramLength; i++)
        {
            if (!positions.TryGetValue(string.Join(" ", words, i, _minNgramLength), out var starts)) continue;
            foreach (int p in starts)
            {
                // When the previous text word also matches the previous source word, (i - 1, p - 1) is a shared
                // minNgramLength-gram too and its run already covers this one: extend each aligned run (diagonal)
                // once, from its start, so total extension work is bounded by the number of aligned word pairs
                // instead of growing with the cube of repeated words.
                if (i > 0 && p > 0 &&
                    string.Equals(words[i - 1], sourceWords[p - 1], StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                int length = _minNgramLength;
                while (i + length < words.Length && p + length < sourceWords.Length &&
                       string.Equals(words[i + length], sourceWords[p + length], StringComparison.OrdinalIgnoreCase))
                {
                    length++;
                }

                if (length > longestMatch)
                {
                    longestMatch = length;
                    longestStart = i;
                }
            }
        }

        string longestMatchText = longestMatch > 0 ? string.Join(" ", words, longestStart, longestMatch) : string.Empty;

        if (totalNgrams > 0 && totalMatches > 0)
        {
            double overlapScore = (double)totalMatches / totalNgrams;

            if (overlapScore >= _threshold)
            {
                findings.Add(new SafetyFinding
                {
                    Category = SafetyCategory.CopyrightViolation,
                    Severity = overlapScore > 0.6 ? SafetySeverity.High : SafetySeverity.Medium,
                    Confidence = Math.Min(1.0, overlapScore),
                    Description = $"Potential copyright infringement of '{sourceName}': {overlapScore:P1} n-gram overlap " +
                                  $"(n = {_minNgramLength} to {_minNgramLength + NgramLengths - 1} words). Longest match " +
                                  $"({longestMatch} words): '{longestMatchText}'.",
                    RecommendedAction = overlapScore > 0.5 ? SafetyAction.Block : SafetyAction.Warn,
                    SourceModule = ModuleName
                });
            }
        }

        // Long verbatim copies are reported on their own, whatever the overall overlap.
        if (longestMatch >= VerbatimWords)
        {
            double verbatimConfidence = Math.Min(1.0, longestMatch / 15.0);
            findings.Add(new SafetyFinding
            {
                Category = SafetyCategory.CopyrightViolation,
                Severity = longestMatch >= 15 ? SafetySeverity.High : SafetySeverity.Medium,
                Confidence = verbatimConfidence,
                Description = $"Verbatim match detected: {longestMatch} consecutive words match '{sourceName}'.",
                RecommendedAction = longestMatch >= 15 ? SafetyAction.Block : SafetyAction.Warn,
                SourceModule = ModuleName
            });
        }
    }

    private static string[] TokenizeWords(string text)
    {
        return text.Split(new[] { ' ', '\t', '\n', '\r', ',', ';', ':', '(', ')', '[', ']', '{', '}', '"' },
            StringSplitOptions.RemoveEmptyEntries);
    }
}
