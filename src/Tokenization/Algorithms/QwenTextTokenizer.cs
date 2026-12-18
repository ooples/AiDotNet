using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.Tokenization.Algorithms
{
    /// <summary>
    /// The embedded Qwen2 byte-level BPE tokenizer (<see cref="QwenTokenizer"/>) as an <see cref="Interfaces.ITokenizer"/>,
    /// so text conditioners can use it. Like Hugging Face's <c>Qwen2Tokenizer</c> it adds no BOS or EOS to a sequence and
    /// pads with <c>&lt;|endoftext|&gt;</c>.
    /// </summary>
    internal sealed class QwenTextTokenizer : TokenizerBase
    {
        private const string EndOfText = "<|endoftext|>";
        private readonly QwenTokenizer _qwen;

        /// <summary>Wraps <paramref name="qwen"/>.</summary>
        public QwenTextTokenizer(QwenTokenizer qwen)
            : base(BuildVocabulary(qwen), new SpecialTokens
            {
                UnkToken = EndOfText,
                PadToken = EndOfText,
                EosToken = EndOfText,
                ClsToken = string.Empty,
                SepToken = string.Empty,
                BosToken = string.Empty,
                MaskToken = string.Empty,
            })
        {
            _qwen = qwen;
        }

        /// <inheritdoc />
        public override List<string> Tokenize(string text) => _qwen.Encode(text).Select(_qwen.Token).ToList();

        /// <inheritdoc />
        protected override string CleanupTokens(List<string> tokens) => _qwen.Decode(ConvertTokensToIds(tokens));

        /// <summary>
        /// Decodes through the Qwen tokenizer, forwarding <paramref name="skipSpecialTokens"/> as its skip-added-tokens
        /// flag: the base path decodes with Qwen's default, which drops added tokens even when the caller keeps them.
        /// </summary>
        public override string Decode(List<int> tokenIds, bool skipSpecialTokens = true) =>
            tokenIds is null || tokenIds.Count == 0
                ? string.Empty
                : _qwen.Decode(tokenIds, skipAdded: skipSpecialTokens);

        private static global::AiDotNet.Tokenization.Vocabulary.Vocabulary BuildVocabulary(QwenTokenizer qwen)
        {
            if (qwen is null) throw new System.ArgumentNullException(nameof(qwen));
            var map = new Dictionary<string, int>(qwen.VocabularySize, System.StringComparer.Ordinal);
            for (int id = 0; id < qwen.VocabularySize; id++) map[qwen.Token(id)] = id;
            return new global::AiDotNet.Tokenization.Vocabulary.Vocabulary(map, EndOfText);
        }
    }
}
