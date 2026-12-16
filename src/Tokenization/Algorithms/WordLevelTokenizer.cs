using System;
using System.Collections.Generic;
using System.Text.RegularExpressions;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Validation;

namespace AiDotNet.Tokenization.Algorithms
{
    /// <summary>
    /// The Hugging Face <c>tokenizers</c> <c>WordLevel</c> model: every pre-tokenized word maps to its own vocabulary
    /// id, or to the unknown token, with no subword splitting. Loaded from a tokenizer.json whose model is WordLevel.
    /// </summary>
    internal sealed class WordLevelTokenizer : TokenizerBase
    {
        private static readonly TimeSpan RegexTimeout = TimeSpan.FromSeconds(1);

        // Null: the whole text is one word (a tokenizer.json with no pre-tokenizer).
        private readonly Regex? _wordPattern;
        private readonly IReadOnlyList<string> _prefix;
        private readonly IReadOnlyList<string> _suffix;

        internal WordLevelTokenizer(
            IVocabulary vocabulary,
            SpecialTokens specialTokens,
            string? wordPattern,
            IReadOnlyList<string> postProcessorPrefix,
            IReadOnlyList<string> postProcessorSuffix)
            : base(vocabulary, specialTokens)
        {
            Guard.NotNull(postProcessorPrefix);
            Guard.NotNull(postProcessorSuffix);
            _wordPattern = wordPattern is null ? null : new Regex(wordPattern, RegexOptions.CultureInvariant, RegexTimeout);
            _prefix = postProcessorPrefix;
            _suffix = postProcessorSuffix;
        }

        /// <inheritdoc />
        public override List<string> Tokenize(string text)
        {
            var words = new List<string>();
            if (string.IsNullOrEmpty(text))
                return words;

            if (_wordPattern is null)
            {
                words.Add(text);
                return words;
            }

            foreach (Match match in _wordPattern.Matches(text))
            {
                if (match.Length > 0)
                    words.Add(match.Value);
            }

            return words;
        }

        /// <inheritdoc />
        public override List<int> ConvertTokensToIds(List<string> tokens)
        {
            var ids = new List<int>(tokens.Count);
            foreach (var token in tokens)
                ids.Add(Vocabulary.ContainsToken(token) ? Vocabulary.GetTokenId(token) : Vocabulary.GetTokenId(SpecialTokens.UnkToken));
            return ids;
        }

        /// <inheritdoc />
        protected override List<string> AddSpecialTokensToSequence(List<string> tokens)
        {
            var result = new List<string>(_prefix.Count + tokens.Count + _suffix.Count);
            result.AddRange(_prefix);
            result.AddRange(tokens);
            result.AddRange(_suffix);
            return result;
        }

        /// <inheritdoc />
        /// <remarks>The <c>tokenizers</c> default decoder joins the words with a space.</remarks>
        protected override string CleanupTokens(List<string> tokens) => string.Join(" ", tokens);
    }
}
