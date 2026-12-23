using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.Models;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Tokenization.Algorithms
{
    /// <summary>
    /// The tokenizer of Moonshot AI's models (Kimi-VL, Moonlight), published as a <c>tiktoken.model</c> file of byte sequences
    /// and their ranks, with the special tokens in <c>tokenizer_config.json</c>. Special tokens written in a text become their
    /// ids, and none are added around it, as the published tokenizer does.
    /// </summary>
    internal sealed class TiktokenTokenizer : TokenizerBase
    {
        /// <summary>The file with the ranks.</summary>
        public const string ModelFile = "tiktoken.model";

        // The published class numbers 258 special tokens; the last two have no row in the models' token tables.
        private const int SpecialTokenCount = 256;

        // The published class cuts longer runs without (or of only) white space, and longer texts, into pieces of these sizes.
        private const int LongestRun = 25_000, LongestText = 400_000;

        private readonly TiktokenEncoding _encoding;
        private readonly HashSet<string> _skipped;

        /// <param name="encoding">The ranks and special tokens.</param>
        /// <param name="specialTokens">The special tokens' roles.</param>
        internal TiktokenTokenizer(TiktokenEncoding encoding, SpecialTokens specialTokens)
            : base(new Vocabulary.Vocabulary(encoding.Tokens(), specialTokens.UnkToken), specialTokens)
        {
            _encoding = encoding;
            _skipped = new HashSet<string>(specialTokens.GetAllSpecialTokens(), StringComparer.Ordinal);
        }

        /// <summary>Reads the published files.</summary>
        internal static TiktokenTokenizer Load(TokenizerFiles files)
        {
            var config = JObject.Parse(files.Text("tokenizer_config.json"));
            string? type = (string?)config["tokenizer_class"];
            if (type != "TikTokenTokenizer")
                throw new NotSupportedException($"{files.Describe(ModelFile)} belongs to a '{type}'. Only Moonshot AI's TikTokenTokenizer, whose way of splitting text is known, is read.");
            Dictionary<byte[], int> ranks;
            using (var reader = new StringReader(files.Text(ModelFile))) ranks = TiktokenEncoding.ReadRanks(reader);
            var names = new Dictionary<int, string>();
            if (config["added_tokens_decoder"] is JObject added)
                foreach (var token in added.Properties())
                    if (int.TryParse(token.Name, out int id) && (string?)token.Value["content"] is { Length: > 0 } content) names[id] = content;
            var specials = Enumerable.Range(ranks.Count, SpecialTokenCount)
                .Select(id => names.TryGetValue(id, out var name) ? name : $"<|reserved_token_{id}|>").ToList();
            string Named(string role, string fallback)
            {
                var value = config[role];
                string name = (string?)(value is JObject entry ? entry["content"] : value) ?? fallback;
                return specials.Contains(name) ? name : throw new InvalidDataException($"{files.Describe("tokenizer_config.json")} has no token '{name}' for its {role}.");
            }
            return new TiktokenTokenizer(new TiktokenEncoding(ranks, specials, TiktokenPattern.Moonshot), new SpecialTokens
            {
                BosToken = Named("bos_token", "[BOS]"), EosToken = Named("eos_token", "[EOS]"), UnkToken = Named("unk_token", "[UNK]"),
                PadToken = Named("pad_token", "[PAD]"), ClsToken = string.Empty, SepToken = string.Empty, MaskToken = string.Empty,
                AdditionalSpecialTokens = config["additional_special_tokens"] is JArray more
                    ? more.Select(token => (string?)(token is JObject entry ? entry["content"] : token)).OfType<string>().ToList()
                    : new List<string>(),
            });
        }

        /// <inheritdoc/>
        public override List<string> Tokenize(string text)
        {
            if (text is null) throw new ArgumentNullException(nameof(text));
            return Pieces(text).SelectMany(piece => _encoding.Encode(piece)).Select(_encoding.TokenOf).ToList();
        }

        /// <inheritdoc/>
        public override string Decode(List<int> tokenIds, bool skipSpecialTokens = true)
        {
            if (tokenIds is null || tokenIds.Count == 0) return string.Empty;
            return _encoding.Decode(skipSpecialTokens ? tokenIds.Where(id => !_skipped.Contains(_encoding.TokenOf(id))) : tokenIds);
        }

        /// <inheritdoc/>
        protected override string CleanupTokens(List<string> tokens) => _encoding.Decode(ConvertTokensToIds(tokens));

        // A token starts at the character that holds its first byte and ends after the one that holds its last.
        private protected override List<(int Start, int End)> ComputeTokenOffsets(string text, List<string> tokens)
        {
            var characterOf = new List<(int Start, int End)>();
            for (int i = 0; i < text.Length;)
            {
                int width = char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]) ? 2 : 1;
                characterOf.AddRange(Enumerable.Repeat((i, i + width), Encoding.UTF8.GetByteCount(text.Substring(i, width))));
                i += width;
            }
            var offsets = new List<(int Start, int End)>(tokens.Count);
            int at = 0;
            foreach (int id in ConvertTokensToIds(tokens))
            {
                int length = _encoding.ByteLength(id);
                offsets.Add((characterOf[at].Start, characterOf[at + length - 1].End));
                at += length;
            }
            return offsets;
        }

        private static IEnumerable<string> Pieces(string text)
        {
            // Lengths count characters, not UTF-16 units.
            int start = 0, run = 0, total = 0;
            bool space = false;
            for (int i = 0; i < text.Length; i++)
            {
                if (i > 0 && char.IsLowSurrogate(text[i]) && char.IsHighSurrogate(text[i - 1])) continue;
                // Python's str.isspace also counts the four separators from U+001C.
                bool now = char.IsWhiteSpace(text[i]) || text[i] is >= '\u001C' and <= '\u001F';
                if (total == LongestText || (run == LongestRun && now == space))
                {
                    yield return text.Substring(start, i - start);
                    start = i;
                    run = 0;
                    if (total == LongestText) total = 0;
                }
                run = now == space ? run + 1 : 1;
                space = now;
                total++;
            }
            if (start < text.Length) yield return text.Substring(start);
        }
    }
}
