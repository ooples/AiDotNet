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

    // Each source's vocabulary (case-insensitive word -> id) and the suffix automaton of its word-id sequence. The
    // longest verbatim match is the longest run of consecutive text words that the source also holds consecutively
    // (a longest common substring over words), found in one pass over the text: linear in the text and the source
    // however often words repeat, where extending every aligned pair of positions grew with their product.
    private readonly Dictionary<string, int>[] _sourceVocabulary;
    private readonly WordSuffixAutomaton[] _sourceAutomata;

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
        _sourceVocabulary = new Dictionary<string, int>[texts.Length];
        _sourceAutomata = new WordSuffixAutomaton[texts.Length];
        for (int s = 0; s < texts.Length; s++)
        {
            string? name = sourceNames?[s];
            _sourceNames[s] = string.IsNullOrWhiteSpace(name) ? $"source {s + 1}" : name ?? string.Empty;
            _copyrightedNgrams[s] = new HashSet<string>[NgramLengths];
            string[] words = TokenizeWords(texts[s] ?? string.Empty);
            var vocabulary = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
            var ids = new int[words.Length];
            for (int i = 0; i < words.Length; i++)
            {
                if (!vocabulary.TryGetValue(words[i], out int id))
                {
                    id = vocabulary.Count;
                    vocabulary[words[i]] = id;
                }

                ids[i] = id;
            }

            _sourceVocabulary[s] = vocabulary;
            _sourceAutomata[s] = new WordSuffixAutomaton(ids);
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
        // copy matches every word), so the run is measured against the source's own word sequence. Runs shorter
        // than minNgramLength share no n-gram with the source and do not count; ties go to the earliest run.
        var vocabulary = _sourceVocabulary[source];
        var textIds = new int[words.Length];
        for (int i = 0; i < words.Length; i++)
        {
            textIds[i] = vocabulary.TryGetValue(words[i], out int id) ? id : -1;
        }

        var (runLength, runEnd) = _sourceAutomata[source].LongestCommonRun(textIds);
        int longestMatch = runLength >= _minNgramLength ? runLength : 0;
        int longestStart = longestMatch > 0 ? runEnd - longestMatch + 1 : 0;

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

    /// <summary>
    /// The suffix automaton of a word-id sequence (Blumer et al. 1985): every substring of the sequence is a path from
    /// the initial state, built in time linear in the sequence length.
    /// </summary>
    private sealed class WordSuffixAutomaton
    {
        private readonly List<Dictionary<int, int>> _next = new();
        private readonly List<int> _link = new();
        private readonly List<int> _length = new();
        private int _last;

        public WordSuffixAutomaton(int[] sequence)
        {
            AddState(0, -1, new Dictionary<int, int>());
            foreach (int symbol in sequence) Extend(symbol);
        }

        private int AddState(int length, int link, Dictionary<int, int> next)
        {
            _length.Add(length);
            _link.Add(link);
            _next.Add(next);
            return _length.Count - 1;
        }

        private void Extend(int symbol)
        {
            int current = AddState(_length[_last] + 1, -1, new Dictionary<int, int>());
            int p = _last;
            while (p != -1 && !_next[p].ContainsKey(symbol))
            {
                _next[p][symbol] = current;
                p = _link[p];
            }

            if (p == -1)
            {
                _link[current] = 0;
            }
            else
            {
                int q = _next[p][symbol];
                if (_length[p] + 1 == _length[q])
                {
                    _link[current] = q;
                }
                else
                {
                    int clone = AddState(_length[p] + 1, _link[q], new Dictionary<int, int>(_next[q]));
                    while (p != -1 && _next[p].TryGetValue(symbol, out int target) && target == q)
                    {
                        _next[p][symbol] = clone;
                        p = _link[p];
                    }

                    _link[q] = clone;
                    _link[current] = clone;
                }
            }

            _last = current;
        }

        /// <summary>
        /// The longest run of <paramref name="text"/> that occurs in the sequence (ids below 0 occur nowhere), as its
        /// length and the index of its last element; the earliest such run on ties, and (0, -1) when none.
        /// </summary>
        public (int Length, int End) LongestCommonRun(int[] text)
        {
            int state = 0, length = 0, best = 0, bestEnd = -1;
            for (int i = 0; i < text.Length; i++)
            {
                int symbol = text[i];
                if (symbol < 0)
                {
                    state = 0;
                    length = 0;
                    continue;
                }

                while (state != 0 && !_next[state].ContainsKey(symbol))
                {
                    state = _link[state];
                    length = _length[state];
                }

                if (_next[state].TryGetValue(symbol, out int target))
                {
                    state = target;
                    length++;
                }
                else
                {
                    state = 0;
                    length = 0;
                }

                if (length > best)
                {
                    best = length;
                    bestEnd = i;
                }
            }

            return (best, bestEnd);
        }
    }

    private static string[] TokenizeWords(string text)
    {
        return text.Split(new[] { ' ', '\t', '\n', '\r', ',', ';', ':', '(', ')', '[', ']', '{', '}', '"' },
            StringSplitOptions.RemoveEmptyEntries);
    }
}
