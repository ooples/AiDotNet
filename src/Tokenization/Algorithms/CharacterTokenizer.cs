using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.Tokenization.Algorithms
{
    /// <summary>
    /// Character-level tokenizer that splits text into individual characters.
    /// Useful for character-based language models and some RNN architectures.
    /// </summary>
    public class CharacterTokenizer : TokenizerBase
    {
        private static readonly string[] AsciiStrings = CreateAsciiStrings();
        private readonly bool _lowercase;
        private readonly bool _includeWhitespace;
        private string[]? _asciiTokens;
        private int _cachedVocabSize = -1;

        private static string[] CreateAsciiStrings()
        {
            var arr = new string[128];
            for (int i = 0; i < 128; i++)
                arr[i] = ((char)i).ToString();
            return arr;
        }

        private string[] GetAsciiTokens()
        {
            int vocabSize = Vocabulary.Size;
            var cached = _asciiTokens;
            if (cached != null && _cachedVocabSize == vocabSize)
                return cached;

            var table = new string[128];
            var unk = SpecialTokens.UnkToken;
            for (int i = 0; i < 128; i++)
            {
                var s = AsciiStrings[i];
                table[i] = Vocabulary.ContainsToken(s) ? s : unk;
            }
            _asciiTokens = table;
            _cachedVocabSize = vocabSize;
            return table;
        }

        // The construction settings, read back so a model can save this tokenizer and rebuild it exactly.
        internal bool Lowercase => _lowercase;
        internal bool IncludeWhitespace => _includeWhitespace;

        /// <summary>
        /// Creates a new character tokenizer.
        /// </summary>
        public CharacterTokenizer(
            IVocabulary vocabulary,
            SpecialTokens specialTokens,
            bool lowercase = false,
            bool includeWhitespace = true)
            : base(vocabulary, specialTokens)
        {
            _lowercase = lowercase;
            _includeWhitespace = includeWhitespace;
        }

        /// <summary>
        /// Tokenizes text into individual characters.
        /// </summary>
        public override List<string> Tokenize(string text)
        {
            if (string.IsNullOrEmpty(text))
                return new List<string>();

            var characters = new List<string>(text.Length);
            var asciiTokens = GetAsciiTokens();
            var unk = SpecialTokens.UnkToken;
            bool lowercase = _lowercase;
            bool includeWhitespace = _includeWhitespace;

            for (int i = 0; i < text.Length; i++)
            {
                char c = text[i];
                if (lowercase)
                {
                    if (c < 128)
                    {
                        if (c >= 'A' && c <= 'Z')
                            c = (char)(c + 32);
                    }
                    else
                    {
                        c = char.ToLowerInvariant(c);
                    }
                }

                if (!includeWhitespace && char.IsWhiteSpace(c))
                {
                    if (characters.Count == 0 || characters[characters.Count - 1] != " ")
                        characters.Add(" ");
                }
                else if (c < 128)
                {
                    characters.Add(asciiTokens[c]);
                }
                else
                {
                    var charStr = c.ToString();
                    characters.Add(Vocabulary.ContainsToken(charStr) ? charStr : unk);
                }
            }

            return characters;
        }

        /// <summary>
        /// Cleans up tokens and converts them back to text.
        /// </summary>
        protected override string CleanupTokens(List<string> tokens)
        {
            return string.Concat(tokens);
        }

        /// <summary>
        /// Trains a character tokenizer from a corpus.
        /// </summary>
        /// <exception cref="ArgumentNullException">Thrown if corpus is null.</exception>
        /// <exception cref="ArgumentOutOfRangeException">Thrown if minFrequency is less than 1.</exception>
        public static CharacterTokenizer Train(
            IEnumerable<string> corpus,
            SpecialTokens? specialTokens = null,
            bool lowercase = false,
            int minFrequency = 1)
        {
            if (corpus == null)
                throw new ArgumentNullException(nameof(corpus));
            if (minFrequency < 1)
                throw new ArgumentOutOfRangeException(nameof(minFrequency), "Min frequency must be at least 1.");

            specialTokens ??= SpecialTokens.Default();
            var charFrequencies = new Dictionary<char, int>();

            var processedTexts = corpus.Select(text => lowercase ? text.ToLowerInvariant() : text);
            foreach (var processedText in processedTexts)
            {
                foreach (char c in processedText)
                {
                    if (!charFrequencies.ContainsKey(c))
                        charFrequencies[c] = 0;
                    charFrequencies[c]++;
                }
            }

            var vocabulary = new Vocabulary.Vocabulary(specialTokens.UnkToken);
            vocabulary.AddTokens(specialTokens.GetAllSpecialTokens());

            var validChars = charFrequencies
                .Where(kvp => kvp.Value >= minFrequency)
                .OrderByDescending(kvp => kvp.Value)
                .Select(kvp => kvp.Key.ToString());

            vocabulary.AddTokens(validChars);

            return new CharacterTokenizer(vocabulary, specialTokens, lowercase);
        }

        /// <summary>
        /// Creates a character tokenizer with ASCII printable characters.
        /// </summary>
        public static CharacterTokenizer CreateAscii(SpecialTokens? specialTokens = null, bool lowercase = false)
        {
            specialTokens ??= SpecialTokens.Default();
            var asciiChars = Enumerable.Range(32, 95).Select(i => (char)i);

            var vocabulary = new Vocabulary.Vocabulary(specialTokens.UnkToken);
            vocabulary.AddTokens(specialTokens.GetAllSpecialTokens());
            vocabulary.AddTokens(asciiChars.Select(c => c.ToString()));

            return new CharacterTokenizer(vocabulary, specialTokens, lowercase);
        }
    }
}
