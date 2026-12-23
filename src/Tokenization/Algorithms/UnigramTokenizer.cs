using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Validation;

namespace AiDotNet.Tokenization.Algorithms
{
    /// <summary>
    /// Unigram Language Model tokenizer using probabilistic segmentation.
    /// </summary>
    public class UnigramTokenizer : TokenizerBase
    {
        /// <summary>
        /// Penalty subtracted from the lowest piece score to score an unknown character, as in SentencePiece
        /// (<c>kUnkPenalty</c>) and Hugging Face <c>tokenizers</c> (<c>K_UNK_PENALTY</c>).
        /// </summary>
        private const double UnkPenalty = 10.0;

        private readonly Dictionary<string, double> _tokenScores;
        private readonly int _maxTokenLength;
        private readonly double _unkScore;

        // Metaspace pre-tokenizer settings from a tokenizer.json; null replacement keeps the legacy behavior
        // (spaces become U+2581 with no prefix and no word split).
        private readonly string? _metaspaceReplacement;
        private readonly bool _metaspacePrependPrefix;
        private readonly bool _metaspaceSplit;

        // Specials the tokenizer.json post-processor wraps around a single sequence; null uses the base policy.
        private readonly IReadOnlyList<string>? _postProcessorPrefix;
        private readonly IReadOnlyList<string>? _postProcessorSuffix;

        // The tokenizer.json normalizer stages, and whether text no piece covers becomes <0xNN> byte pieces.
        private readonly IReadOnlyList<TextNormalizerStep> _normalizers = Array.Empty<TextNormalizerStep>();
        private readonly bool _byteFallback;

        // The tokenizer.json decoder stages; empty keeps the SentencePiece decoding below.
        private readonly IReadOnlyList<TokenDecoderStep> _decoders = Array.Empty<TokenDecoderStep>();

        // Raw matches are removed before normalization, then normalized matches are removed before segmentation.
        private sealed class AddedTokens
        {
            internal readonly Dictionary<string, (string Content, bool Left, bool Right, bool SingleWord)> Rules = new(StringComparer.Ordinal);
            internal Regex? Pattern { get; private set; }

            internal void Build()
            {
                if (Rules.Count == 0) return;
                var alternatives = Rules.Keys.OrderByDescending(key => key.Length)
                    .Select(key => Rules[key].SingleWord ? @"(?<!\w)" + Regex.Escape(key) + @"(?!\w)" : Regex.Escape(key));
                Pattern = new Regex(string.Join("|", alternatives), RegexOptions.CultureInvariant, TimeSpan.FromSeconds(1));
            }
        }

        private readonly AddedTokens _raw = new();
        private readonly AddedTokens _normalized = new();

        // Whether Metaspace prepends its replacement only where the text begins (prepend_scheme "first").
        private readonly bool _metaspacePrefixFirstOnly;

        /// <summary>
        /// Creates a new unigram tokenizer.
        /// </summary>
        public UnigramTokenizer(
            IVocabulary vocabulary,
            Dictionary<string, double> tokenScores,
            SpecialTokens specialTokens,
            int maxTokenLength = 16)
            : base(vocabulary, specialTokens)
        {
            Guard.NotNull(tokenScores);
            _tokenScores = tokenScores;
            _maxTokenLength = maxTokenLength;
            _unkScore = (tokenScores.Count > 0 ? tokenScores.Values.Min() : 0.0) - UnkPenalty;
        }

        /// <summary>
        /// Creates a unigram tokenizer that reproduces a tokenizer.json pipeline: the Metaspace pre-tokenizer
        /// and the specials its post-processor adds.
        /// </summary>
        /// <param name="vocabulary">The vocabulary.</param>
        /// <param name="tokenScores">The piece log-probabilities.</param>
        /// <param name="specialTokens">The special tokens.</param>
        /// <param name="maxTokenLength">The longest piece, in UTF-16 code units.</param>
        /// <param name="metaspaceReplacement">The Metaspace replacement string, or null when there is no Metaspace pre-tokenizer.</param>
        /// <param name="metaspacePrependPrefix">Whether Metaspace prepends the replacement (prepend_scheme always/first, or add_prefix_space).</param>
        /// <param name="metaspaceSplit">Whether Metaspace splits the text into words at each replacement.</param>
        /// <param name="postProcessorPrefix">Specials the post-processor puts before the sequence.</param>
        /// <param name="postProcessorSuffix">Specials the post-processor puts after the sequence.</param>
        /// <param name="normalizers">The normalizer stages.</param>
        /// <param name="byteFallback">Whether text no piece covers becomes byte pieces.</param>
        /// <param name="addedTokens">The added tokens, and whether each takes the whitespace to its left and right with it.</param>
        /// <param name="metaspacePrefixFirstOnly">Whether only the beginning of the text gets the prefix (prepend_scheme first).</param>
        /// <param name="decoders">The decoder stages; empty for the usual SentencePiece decoding.</param>
        internal UnigramTokenizer(
            IVocabulary vocabulary,
            Dictionary<string, double> tokenScores,
            SpecialTokens specialTokens,
            int maxTokenLength,
            string? metaspaceReplacement,
            bool metaspacePrependPrefix,
            bool metaspaceSplit,
            IReadOnlyList<string> postProcessorPrefix,
            IReadOnlyList<string> postProcessorSuffix,
            IReadOnlyList<TextNormalizerStep> normalizers,
            bool byteFallback,
            IReadOnlyList<(string Content, bool StripLeft, bool StripRight, bool Normalized, bool SingleWord)> addedTokens,
            bool metaspacePrefixFirstOnly,
            IReadOnlyList<TokenDecoderStep> decoders)
            : this(vocabulary, tokenScores, specialTokens, maxTokenLength)
        {
            Guard.NotNull(postProcessorPrefix);
            Guard.NotNull(postProcessorSuffix);
            _metaspaceReplacement = string.IsNullOrEmpty(metaspaceReplacement) ? null : metaspaceReplacement;
            _metaspacePrependPrefix = metaspacePrependPrefix;
            _metaspaceSplit = metaspaceSplit;
            _postProcessorPrefix = postProcessorPrefix;
            _postProcessorSuffix = postProcessorSuffix;
            Guard.NotNull(normalizers);
            _normalizers = normalizers;
            _byteFallback = byteFallback;
            Guard.NotNull(addedTokens);
            foreach (var (content, left, right, normalized, singleWord) in addedTokens)
            {
                string key = normalized ? Normalize(content, 0, true).Text : content;
                if (key.Length > 0)
                    (normalized ? _normalized : _raw).Rules[key] = (content, left, right, singleWord);
            }
            _raw.Build();
            _normalized.Build();
            _metaspacePrefixFirstOnly = metaspacePrefixFirstOnly;
            Guard.NotNull(decoders);
            _decoders = decoders;
        }

        // What a saved model records to build the same tokenizer; one with a pipeline is recorded by its files instead.
        internal IReadOnlyDictionary<string, double> TokenScores => _tokenScores;
        internal int MaxTokenLength => _maxTokenLength;
        internal bool HasPipeline => _postProcessorPrefix is not null;

        /// <summary>
        /// Tokenizes text using Viterbi algorithm for optimal segmentation.
        /// </summary>
        public override List<string> Tokenize(string text) => TokenizeCore(text, null);

        private protected override List<(int Start, int End)> ComputeTokenOffsets(string text, List<string> tokens)
        {
            var offsets = new List<(int Start, int End)>(tokens.Count);
            TokenizeCore(text, offsets);
            return offsets;
        }

        private AlignedText Normalize(string text, int offset, bool first)
        {
            var aligned = AlignedText.FromOriginal(text, offset);
            foreach (var normalizer in _normalizers) aligned = normalizer.Apply(aligned, first);
            return aligned;
        }

        private List<string> TokenizeCore(string text, List<(int Start, int End)>? offsets)
        {
            var tokens = new List<string>();
            if (string.IsNullOrEmpty(text)) return tokens;
            if (_normalizers.Count == 0 && _raw.Pattern is null && _normalized.Pattern is null)
            {
                var pieces = TokenizeSection(text, isFirst: true);
                offsets?.AddRange(AlignTokensToText(text, pieces));
                return pieces;
            }

            void Section(AlignedText aligned, int start, int end, bool raw)
            {
                if (end <= start) return;
                string part = aligned.Text.Substring(start, end - start);
                if (raw)
                {
                    Split(Normalize(part, start, start == 0), _normalized, false);
                    return;
                }

                var pieces = TokenizeSection(part, isFirst: tokens.Count == 0);
                tokens.AddRange(pieces);
                if (offsets is null) return;
                foreach (var (from, to) in AlignTokensToText(part, pieces))
                    offsets.Add(to > from ? (aligned.Start[start + from], aligned.End[start + to - 1]) : (0, 0));
            }

            void Split(AlignedText aligned, AddedTokens added, bool raw)
            {
                int at = 0;
                if (added.Pattern is { } pattern)
                {
                    foreach (Match match in pattern.Matches(aligned.Text))
                    {
                        var rule = added.Rules[match.Value];
                        int start = match.Index, end = start + match.Length;
                        if (start < at) continue;
                        if (rule.Left)
                            while (start > at && char.IsWhiteSpace(aligned.Text[start - 1])) start--;
                        if (rule.Right)
                            while (end < aligned.Text.Length && char.IsWhiteSpace(aligned.Text[end])) end++;
                        Section(aligned, at, start, raw);
                        tokens.Add(rule.Content);
                        offsets?.Add((aligned.Start[start], aligned.End[end - 1]));
                        at = end;
                    }
                }
                Section(aligned, at, aligned.Text.Length, raw);
            }

            if (_raw.Pattern is null) Split(Normalize(text, 0, true), _normalized, false);
            else Split(AlignedText.FromOriginal(text, 0), _raw, true);
            return tokens;
        }

        // Each ordinary section has already been normalized once.
        private List<string> TokenizeSection(string text, bool isFirst)
        {
            if (_metaspaceReplacement is null)
            {
                return ViterbiSegment(text.Replace(" ", "\u2581"));
            }

            // Hugging Face Metaspace: replace spaces, prepend the replacement unless the text already starts
            // with it, then (split = true) cut before every replacement so pieces never span words.
            string replacement = _metaspaceReplacement;
            var normalized = text.Replace(" ", replacement);
            if (_metaspacePrependPrefix && (isFirst || !_metaspacePrefixFirstOnly) && !normalized.StartsWith(replacement, StringComparison.Ordinal))
                normalized = replacement + normalized;

            if (!_metaspaceSplit)
                return ViterbiSegment(normalized);

            var tokens = new List<string>();
            int wordStart = 0;
            while (wordStart < normalized.Length)
            {
                int next = normalized.IndexOf(replacement, wordStart + 1, StringComparison.Ordinal);
                int wordEnd = next < 0 ? normalized.Length : next;
                tokens.AddRange(ViterbiSegment(normalized.Substring(wordStart, wordEnd - wordStart)));
                wordStart = wordEnd;
            }

            return tokens;
        }

        /// <inheritdoc />
        protected override List<string> AddSpecialTokensToSequence(List<string> tokens)
        {
            if (_postProcessorPrefix is null || _postProcessorSuffix is null)
                return base.AddSpecialTokensToSequence(tokens);

            var result = new List<string>(_postProcessorPrefix.Count + tokens.Count + _postProcessorSuffix.Count);
            result.AddRange(_postProcessorPrefix);
            result.AddRange(tokens);
            result.AddRange(_postProcessorSuffix);
            return result;
        }

        /// <inheritdoc />
        protected override int SpecialTokensAddedCount =>
            _postProcessorPrefix is null || _postProcessorSuffix is null
                ? base.SpecialTokensAddedCount
                : _postProcessorPrefix.Count + _postProcessorSuffix.Count;

        /// <summary>
        /// Viterbi over the unigram lattice, as SentencePiece and Hugging Face <c>tokenizers</c> build it: the
        /// candidates at each position are the vocabulary pieces starting there, plus an unknown piece of a single
        /// character (scored min score - 10) only when no single-character piece covers that character. A
        /// multi-character out-of-vocabulary substring is never a candidate. Consecutive unknown characters are
        /// fused into one unknown token (the <c>fuse_unk</c> behavior of the Hugging Face Unigram model).
        /// </summary>
        private List<string> ViterbiSegment(string text)
        {
            int n = text.Length;
            var bestScore = new double[n + 1];
            var bestPrev = new int[n + 1];
            var bestIsUnk = new bool[n + 1];
            for (int i = 1; i <= n; i++)
            {
                bestScore[i] = double.NegativeInfinity;
                bestPrev[i] = -1;
            }

            for (int start = 0; start < n; start++)
            {
                if (double.IsNegativeInfinity(bestScore[start]))
                    continue; // inside a surrogate pair

                int charLength = char.IsHighSurrogate(text[start]) && start + 1 < n && char.IsLowSurrogate(text[start + 1]) ? 2 : 1;
                bool hasSingleCharPiece = false;

                int maxLen = Math.Min(n - start, _maxTokenLength);
                for (int len = 1; len <= maxLen; len++)
                {
                    if (!_tokenScores.TryGetValue(text.Substring(start, len), out double score))
                        continue;

                    if (len == charLength)
                        hasSingleCharPiece = true;

                    double total = bestScore[start] + score;
                    if (total > bestScore[start + len])
                    {
                        bestScore[start + len] = total;
                        bestPrev[start + len] = start;
                        bestIsUnk[start + len] = false;
                    }
                }

                if (!hasSingleCharPiece)
                {
                    double total = bestScore[start] + _unkScore;
                    if (total > bestScore[start + charLength])
                    {
                        bestScore[start + charLength] = total;
                        bestPrev[start + charLength] = start;
                        bestIsUnk[start + charLength] = true;
                    }
                }
            }

            var tokens = new List<string>();
            bool previousWasUnk = false;
            int unkEnd = 0;
            int pos = n;
            while (pos > 0)
            {
                int prevPos = bestPrev[pos];
                string token = text.Substring(prevPos, pos - prevPos);
                bool isUnk = bestIsUnk[pos] || !Vocabulary.ContainsToken(token);
                if (isUnk && !previousWasUnk) unkEnd = pos;
                if (!isUnk)
                    tokens.Add(token);
                // Adjacent unknown characters are one unknown token, added where the run begins.
                else if (prevPos == 0 || !(bestIsUnk[prevPos] || !Vocabulary.ContainsToken(text.Substring(bestPrev[prevPos], prevPos - bestPrev[prevPos]))))
                    AddUnknownReversed(tokens, text.Substring(prevPos, unkEnd - prevPos));

                previousWasUnk = isUnk;
                pos = prevPos;
            }

            tokens.Reverse();
            return tokens;
        }

        // The unknown token, or with byte fallback the run's UTF-8 bytes when every one of them is a piece.
        private void AddUnknownReversed(List<string> tokens, string run)
        {
            if (_byteFallback)
            {
                var pieces = System.Text.Encoding.UTF8.GetBytes(run).Select(b => $"<0x{b:X2}>").Reverse().ToList();
                if (pieces.All(Vocabulary.ContainsToken))
                {
                    tokens.AddRange(pieces);
                    return;
                }
            }

            tokens.Add(SpecialTokens.UnkToken);
        }

        /// <inheritdoc />
        protected override string CleanupTokens(List<string> tokens)
        {
            if (_decoders.Count > 0)
                return string.Concat(_decoders.Aggregate(new List<string>(tokens), (current, step) => step.Apply(current)));

            if (_byteFallback)
            {
                var decoded = new System.Text.StringBuilder();
                var bytes = new List<byte>();
                void Flush()
                {
                    if (bytes.Count == 0) return;
                    decoded.Append(System.Text.Encoding.UTF8.GetString(bytes.ToArray()));
                    bytes.Clear();
                }

                foreach (string token in tokens)
                {
                    if (token.Length == 6 && token.StartsWith("<0x", StringComparison.Ordinal) && token[5] == '>'
                        && byte.TryParse(token.Substring(3, 2), System.Globalization.NumberStyles.HexNumber,
                            System.Globalization.CultureInfo.InvariantCulture, out byte value))
                        bytes.Add(value);
                    else
                    {
                        Flush();
                        decoded.Append(token);
                    }
                }
                Flush();
                return decoded.ToString().Replace(_metaspaceReplacement ?? "\u2581", " ").TrimStart();
            }
            return string.Concat(tokens).Replace("\u2581", " ").TrimStart();
        }

        /// <summary>
        /// Trains a unigram tokenizer from a corpus.
        /// </summary>
        public static UnigramTokenizer Train(
            IEnumerable<string> corpus,
            int vocabSize = 8000,
            SpecialTokens? specialTokens = null)
        {
            if (corpus == null)
                throw new ArgumentNullException(nameof(corpus));

            specialTokens ??= SpecialTokens.Default();
            var corpusList = corpus.ToList();

            // Build initial vocabulary from substrings
            var substringCounts = new Dictionary<string, int>();
            var normalizedTexts = corpusList.Select(text => text.Replace(" ", "\u2581"));
            foreach (var normalized in normalizedTexts)
            {
                for (int i = 0; i < normalized.Length; i++)
                {
                    for (int len = 1; len <= Math.Min(16, normalized.Length - i); len++)
                    {
                        string sub = normalized.Substring(i, len);
                        if (!substringCounts.ContainsKey(sub))
                            substringCounts[sub] = 0;
                        substringCounts[sub]++;
                    }
                }
            }

            // Take top substrings
            var topSubstrings = substringCounts
                .OrderByDescending(kvp => kvp.Value)
                .Take(vocabSize)
                .ToDictionary(kvp => kvp.Key, kvp => kvp.Value);

            // Convert counts to log probabilities
            double total = topSubstrings.Values.Sum();
            if (total < double.Epsilon)
                throw new InvalidOperationException("Cannot compute log probabilities: total count is zero.");

            var tokenScores = topSubstrings.ToDictionary(
                kvp => kvp.Key,
                kvp => Math.Log(kvp.Value / total));

            var vocabulary = new Vocabulary.Vocabulary(specialTokens.UnkToken);
            vocabulary.AddTokens(specialTokens.GetAllSpecialTokens());
            vocabulary.AddTokens(tokenScores.Keys);

            return new UnigramTokenizer(vocabulary, tokenScores, specialTokens);
        }
    }
}
