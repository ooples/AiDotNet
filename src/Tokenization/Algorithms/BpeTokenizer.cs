using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Validation;

namespace AiDotNet.Tokenization.Algorithms
{
    /// <summary>
    /// Byte-Pair Encoding (BPE) tokenizer implementation for subword tokenization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// BPE is a data compression algorithm adapted for NLP that learns to merge frequent
    /// character sequences into subword units. It's used by GPT, GPT-2, GPT-3, and many
    /// other modern language models.
    /// </para>
    /// <para><b>For Beginners:</b> BPE is like learning common letter combinations. Imagine
    /// you're creating shorthand notes:
    ///
    /// 1. Start with individual letters: "t", "h", "e", " ", "c", "a", "t"
    /// 2. Notice "th" appears often, so create a symbol for it: "th", "e", " ", ...
    /// 3. Notice "the" appears often, merge again: "the", " ", "cat"
    /// 4. Keep merging until you have a good vocabulary size
    ///
    /// This way, common words like "the" become single tokens, while rare words like
    /// "cryptocurrency" might be split into "crypt" + "ocurrency" or similar subwords.
    ///
    /// Benefits:
    /// - No out-of-vocabulary words (any text can be tokenized)
    /// - Common words are single tokens (efficient)
    /// - Rare words are split into meaningful subwords (handles new words)
    ///
    /// Example tokenization of "unhappiness":
    /// - Full word not in vocabulary, so split into subwords
    /// - Possible result: ["un", "happiness"] or ["un", "happy", "ness"]
    /// </para>
    /// </remarks>
    public class BpeTokenizer : TokenizerBase
    {
        private static readonly TimeSpan RegexTimeout = TimeSpan.FromSeconds(1);
        private readonly Dictionary<(string, string), int> _bpeMerges;
        private readonly Dictionary<string, List<string>> _cache;
        private readonly Regex _patternRegex;

        // Byte-level BPE (GPT-2 / Radford et al. 2019): the vocabulary and merges live in a "byte-mapped"
        // alphabet where every one of the 256 byte values is a single visible Unicode character (space is
        // 'Ġ', newline 'Ċ', …). When enabled, encoding UTF-8-encodes each pre-token, maps its bytes into this
        // alphabet before merging, and decoding maps the characters back to bytes and UTF-8-decodes. This is
        // what GPT-2/GPT-3/RoBERTa/CLIP and every GGUF/Hugging Face BPE checkpoint use, so a raw-character BPE
        // can never reproduce their token boundaries. Left off by default so corpus-trained char-level
        // tokenizers keep their existing behavior.
        private readonly bool _byteLevel;
        private readonly Dictionary<byte, char>? _byteEncoder;
        private readonly Dictionary<char, byte>? _byteDecoder;

        // Added/control tokens (e.g. GPT-2 "<|endoftext|>", ChatML "<|im_start|>") are matched as whole units
        // before byte-level BPE, exactly like Hugging Face's added-token handling: the text is split on them,
        // the token itself is emitted verbatim (it is its own vocabulary entry), and only the surrounding
        // spans run through BPE. Without this a control token would be shattered into byte pieces. Null when
        // the tokenizer has no added tokens.
        private readonly Regex? _specialSplitRegex;

        // Causal-LM special-token policy: GPT/Llama tokenizers optionally prepend a single BOS and never
        // append EOS or wrap the prompt in BERT [CLS]/[SEP]. Driven by the checkpoint's add_bos_token flag.
        private readonly bool _addBosToken;
        private readonly string? _bosToken;

        // The tokenizer.json stages around BPE (normalizer, pre-tokenization, byte fallback, post-processor,
        // decoders) when the tokenizer was loaded from one; null keeps the plain behavior of the public constructor.
        private readonly BpePipelineOptions? _pipeline;

        /// <summary>Whether the vocabulary marks the last symbol of a word, as CLIP's does with <c>&lt;/w&gt;</c>.</summary>
        internal bool MarksWordEnds => _pipeline is { EndOfWordSuffix.Length: > 0 };

        /// <summary>
        /// Creates a new BPE tokenizer with the specified vocabulary and merge rules.
        /// </summary>
        /// <param name="vocabulary">The vocabulary containing all valid tokens.</param>
        /// <param name="merges">The BPE merges (pairs of tokens to merge and their priority order).</param>
        /// <param name="specialTokens">The special tokens configuration. Defaults to GPT-style tokens.</param>
        /// <param name="pattern">The regex pattern for pre-tokenization. Defaults to GPT-2 pattern.</param>
        /// <remarks>
        /// <para><b>For Beginners:</b> Most users should use the Train method or load a pretrained
        /// tokenizer instead of calling this constructor directly. The merges dictionary contains
        /// rules like ("t", "h") -> 0 meaning "merge t and h first" (lower number = higher priority).
        /// </para>
        /// </remarks>
        /// <param name="byteLevel">
        /// When <c>true</c>, encode/decode use the GPT-2 byte-level alphabet (see <see cref="_byteLevel"/>).
        /// Required for any vocabulary whose tokens are byte-mapped (GPT-2/RoBERTa/CLIP/GGUF checkpoints).
        /// </param>
        /// <param name="specialTokenStrings">
        /// Added/control token strings to match as whole units before BPE (e.g. <c>&lt;|im_start|&gt;</c>).
        /// Must already be present in <paramref name="vocabulary"/>. Null/empty to disable.
        /// </param>
        public BpeTokenizer(
            IVocabulary vocabulary,
            Dictionary<(string, string), int> merges,
            SpecialTokens? specialTokens = null,
            string? pattern = null,
            bool byteLevel = false,
            IEnumerable<string>? specialTokenStrings = null,
            bool addBosToken = false,
            string? bosToken = null)
            : base(vocabulary, specialTokens ?? SpecialTokens.Gpt())
        {
            Guard.NotNull(merges);
            _bpeMerges = merges;
            _cache = new Dictionary<string, List<string>>();

            _byteLevel = byteLevel;
            _addBosToken = addBosToken;
            _bosToken = bosToken;

            // Build the added-token splitter, longest-first so a longer token wins over a prefix of it.
            var specials = specialTokenStrings?.Where(s => !string.IsNullOrEmpty(s)).Distinct().ToList();
            WholeTokens = specials ?? new List<string>();
            if (specials is { Count: > 0 })
            {
                var alternation = string.Join(
                    "|", specials.OrderByDescending(s => s.Length).Select(Regex.Escape));
                _specialSplitRegex = new Regex(alternation, RegexOptions.Compiled, RegexTimeout);
            }
            if (byteLevel)
            {
                _byteEncoder = BuildByteToUnicode();
                _byteDecoder = new Dictionary<char, byte>(_byteEncoder.Count);
                foreach (var kv in _byteEncoder)
                {
                    _byteDecoder[kv.Value] = kv.Key;
                }
            }

            // Default GPT-2 pattern for pre-tokenization
            pattern ??= @"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
            _patternRegex = new Regex(pattern, RegexOptions.Compiled, RegexTimeout);
        }

        // What a saved model records to build the same tokenizer; one with a pipeline is recorded by its files instead.
        internal IReadOnlyDictionary<(string, string), int> Merges => _bpeMerges;
        internal IReadOnlyList<string> WholeTokens { get; }
        internal string Pattern => _patternRegex.ToString();
        internal bool ByteLevel => _byteLevel;
        internal bool AddBosToken => _addBosToken;
        internal string? BosToken => _bosToken;
        internal bool HasPipeline => _pipeline is not null;

        /// <summary>
        /// Creates a BPE tokenizer that runs the stages of a Hugging Face tokenizer.json around BPE.
        /// </summary>
        internal BpeTokenizer(
            IVocabulary vocabulary,
            Dictionary<(string, string), int> merges,
            SpecialTokens specialTokens,
            string? pattern,
            bool byteLevel,
            IEnumerable<string>? specialTokenStrings,
            BpePipelineOptions pipeline)
            : this(vocabulary, merges, specialTokens, pattern, byteLevel, specialTokenStrings)
        {
            Guard.NotNull(pipeline);
            _pipeline = pipeline;
        }

        /// <summary>
        /// Builds the GPT-2 byte-to-Unicode table: a reversible map from all 256 byte values onto visible,
        /// non-whitespace Unicode code points, matching <c>bytes_to_unicode()</c> in the GPT-2 encoder and
        /// Hugging Face's ByteLevel pre-tokenizer exactly.
        /// </summary>
        internal static Dictionary<byte, char> BuildByteToUnicode()
        {
            // The three "printable" byte ranges GPT-2's bytes_to_unicode keeps as-is:
            // '!'..'~' (0x21..0x7E), U+00A1..U+00AC, and U+00AE..U+00FF. Code points are written numerically
            // to keep this source file pure ASCII.
            var bs = new List<int>();
            for (int i = 0x21; i <= 0x7E; i++) bs.Add(i);
            for (int i = 0xA1; i <= 0xAC; i++) bs.Add(i);
            for (int i = 0xAE; i <= 0xFF; i++) bs.Add(i);

            var cs = new List<int>(bs);
            int n = 0;
            for (int b = 0; b < 256; b++)
            {
                if (!bs.Contains(b))
                {
                    bs.Add(b);
                    cs.Add(256 + n);
                    n++;
                }
            }

            var map = new Dictionary<byte, char>(256);
            for (int i = 0; i < bs.Count; i++)
            {
                map[(byte)bs[i]] = (char)cs[i];
            }

            return map;
        }

        // Maps a pre-token to the GPT-2 byte-level alphabet: UTF-8 bytes -> visible characters.
        private string ToByteLevel(string word)
        {
            var encoder = _byteEncoder
                ?? throw new InvalidOperationException("Byte-level encoder is not initialized.");
            return MapBytes(word, encoder);
        }

        // UTF-8-encodes a string and maps each byte through the GPT-2 byte-to-Unicode table.
        private static string MapBytes(string word, Dictionary<byte, char> encoder)
        {
            var bytes = Encoding.UTF8.GetBytes(word);
            var chars = new char[bytes.Length];
            for (int i = 0; i < bytes.Length; i++)
            {
                chars[i] = encoder[bytes[i]];
            }

            return new string(chars);
        }

        /// <summary>
        /// Trains a BPE tokenizer from a text corpus by learning merge rules.
        /// </summary>
        /// <param name="corpus">The training corpus - a collection of text strings.</param>
        /// <param name="vocabSize">The desired vocabulary size (number of unique tokens).</param>
        /// <param name="specialTokens">The special tokens configuration. Defaults to GPT-style tokens.</param>
        /// <param name="pattern">The regex pattern for pre-tokenization. Defaults to GPT-2 pattern.</param>
        /// <returns>A trained BPE tokenizer ready to tokenize text.</returns>
        /// <remarks>
        /// <para><b>For Beginners:</b> Training learns which letter combinations appear most
        /// frequently in your text. For example, if training on English text:
        ///
        /// 1. The algorithm starts with all individual characters as tokens
        /// 2. It counts all adjacent character pairs in the corpus
        /// 3. The most frequent pair (e.g., "t" + "h") becomes a new token "th"
        /// 4. This repeats until reaching the desired vocabulary size
        ///
        /// Larger vocabulary = longer sequences become single tokens = faster inference
        /// but more memory. Typical sizes: 30,000-50,000 tokens.
        /// </para>
        /// </remarks>
        public static BpeTokenizer Train(
            IEnumerable<string> corpus,
            int vocabSize,
            SpecialTokens? specialTokens = null,
            string? pattern = null,
            bool byteLevel = false)
        {
            if (corpus == null)
                throw new ArgumentNullException(nameof(corpus));
            if (vocabSize < 1)
                throw new ArgumentOutOfRangeException(nameof(vocabSize), "Vocabulary size must be at least 1.");

            BuildCancellation.ThrowIfRequested();
            var corpusList = new List<string>();
            foreach (var item in corpus)
            {
                BuildCancellation.ThrowIfRequested();
                corpusList.Add(item);
            }
            BuildCancellation.ThrowIfRequested();
            specialTokens ??= SpecialTokens.Gpt();

            // Byte-level training learns merges over the GPT-2 byte alphabet, so the trained vocabulary is
            // byte-mapped and encode/decode round-trip any input exactly (as they do at inference).
            var byteEncoder = byteLevel ? BuildByteToUnicode() : null;

            // Step 1: Build character vocabulary
            var vocabulary = new Vocabulary.Vocabulary(specialTokens.UnkToken);

            // Add special tokens first
            foreach (var token in specialTokens.GetAllSpecialTokens())
            {
                vocabulary.AddToken(token);
            }

            // Handle empty corpus - return minimal tokenizer with only special tokens
            if (corpusList.Count == 0)
            {
                var emptyMerges = new Dictionary<(string, string), int>();
                pattern ??= @"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
                return new BpeTokenizer(vocabulary, emptyMerges, specialTokens, pattern, byteLevel);
            }

            // Step 2: Pre-tokenize and get word frequencies
            pattern ??= @"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
            var preTokenRegex = new Regex(pattern, RegexOptions.Compiled, RegexTimeout);

            var wordFreqs = new Dictionary<string, int>();
            foreach (var text in corpusList)
            {
                BuildCancellation.ThrowIfRequested();
                var words = preTokenRegex.Matches(text)
                    .Cast<Match>()
                    .Select(m => m.Value);

                foreach (var rawWord in words)
                {
                    BuildCancellation.ThrowIfRequested();
                    var word = byteEncoder is null ? rawWord : MapBytes(rawWord, byteEncoder);
                    wordFreqs[word] = wordFreqs.GetValueOrDefault(word, 0) + 1;
                }
            }

            // Step 3: Initialize word representations as character sequences
            var splits = new Dictionary<string, List<string>>();
            foreach (var word in wordFreqs.Keys)
            {
                BuildCancellation.ThrowIfRequested();
                var charStrings = word.Select(c => c.ToString()).ToList();
                splits[word] = charStrings;

                // Add characters to vocabulary
                foreach (var charStr in charStrings)
                {
                    vocabulary.AddToken(charStr);
                }
            }

            // Step 4: Iteratively merge the most frequent pair
            var merges = new Dictionary<(string, string), int>();
            var mergeOrder = 0;

            while (vocabulary.Size < vocabSize)
            {
                BuildCancellation.ThrowIfRequested();

                // Count pairs
                var pairFreqs = new Dictionary<(string, string), int>();
                foreach (var (word, split) in splits)
                {
                    var freq = wordFreqs[word];
                    for (int i = 0; i < split.Count - 1; i++)
                    {
                        var pair = (split[i], split[i + 1]);
                        pairFreqs[pair] = pairFreqs.GetValueOrDefault(pair, 0) + freq;
                    }
                }

                if (pairFreqs.Count == 0)
                    break;

                // Find most frequent pair
                var bestPair = pairFreqs.OrderByDescending(p => p.Value).First().Key;

                // Add merge
                merges[bestPair] = mergeOrder++;

                // Add merged token to vocabulary
                var newToken = bestPair.Item1 + bestPair.Item2;
                vocabulary.AddToken(newToken);

                // Update splits
                var newSplits = new Dictionary<string, List<string>>();
                foreach (var (word, split) in splits)
                {
                    var newSplit = new List<string>();
                    int i = 0;
                    while (i < split.Count)
                    {
                        if (i < split.Count - 1 && split[i] == bestPair.Item1 && split[i + 1] == bestPair.Item2)
                        {
                            newSplit.Add(newToken);
                            i += 2;
                        }
                        else
                        {
                            newSplit.Add(split[i]);
                            i++;
                        }
                    }
                    newSplits[word] = newSplit;
                }
                splits = newSplits;
            }

            return new BpeTokenizer(vocabulary, merges, specialTokens, pattern, byteLevel);
        }

        /// <summary>
        /// Tokenizes text into BPE tokens.
        /// </summary>
        public override List<string> Tokenize(string text)
        {
            if (string.IsNullOrEmpty(text))
                return new List<string>();

            var tokens = new List<string>();
            TokenizeCore(text, tokens, offsets: null);
            return tokens;
        }

        /// <inheritdoc />
        /// <remarks>
        /// Exact offsets from the tokenization itself: byte-level pieces map their bytes back to the characters
        /// they encode (a piece holding part of a multi-byte character covers that whole character, as Hugging Face
        /// reports), and normalized text maps back through its alignment.
        /// </remarks>
        private protected override List<(int Start, int End)> ComputeTokenOffsets(string text, List<string> tokens)
        {
            var recomputed = new List<string>(tokens.Count);
            var offsets = new List<(int Start, int End)>(tokens.Count);
            TokenizeCore(text, recomputed, offsets);
            return offsets;
        }

        // Splits on added tokens (emitted verbatim, matched on the raw text as Hugging Face does) and runs the spans
        // between them through normalization, pre-tokenization and BPE.
        private void TokenizeCore(string text, List<string> tokens, List<(int Start, int End)>? offsets)
        {
            // No added tokens: run the whole text through BPE.
            if (_specialSplitRegex is null)
            {
                TokenizeChunk(text, 0, text, tokens, offsets);
                return;
            }

            // Split on added/control tokens, emitting each verbatim and BPE-ing only the spans between them.
            int last = 0;
            foreach (Match m in _specialSplitRegex.Matches(text))
            {
                if (m.Index > last)
                {
                    TokenizeChunk(text.Substring(last, m.Index - last), last, text, tokens, offsets);
                }

                tokens.Add(m.Value);
                offsets?.Add((m.Index, m.Index + m.Length));
                last = m.Index + m.Length;
            }

            if (last < text.Length)
            {
                TokenizeChunk(text.Substring(last), last, text, tokens, offsets);
            }
        }

        // Runs one span of ordinary text (no added tokens), which starts at chunkOffset in the input, through the
        // normalizer, pre-tokenization and BPE.
        private void TokenizeChunk(
            string chunk, int chunkOffset, string fullText, List<string> tokens, List<(int Start, int End)>? offsets)
        {
            // The alignment is only built when offsets are requested or a normalizer rewrites the text.
            AlignedText? aligned = null;
            string normalized = chunk;
            bool normalize = _pipeline is { Normalizers.Count: > 0 };
            if (offsets is not null || normalize)
            {
                var current = AlignedText.FromOriginal(chunk, chunkOffset);
                if (_pipeline is not null)
                {
                    foreach (var step in _pipeline.Normalizers)
                        current = step.Apply(current, chunkOffset == 0);
                }

                aligned = current;
                normalized = current.Text;
            }

            foreach (var (index, length) in PreTokenize(normalized))
            {
                var rawWord = normalized.Substring(index, length);
                if (_byteLevel)
                    EncodeByteLevelWord(rawWord, index, aligned, fullText, tokens, offsets);
                else
                    EncodeCharacterWord(rawWord, index, aligned, fullText, tokens, offsets);
            }
        }

        // The words BPE runs over: the pre-tokenizer regex matches, the whole segment when the tokenizer.json has no
        // pre-tokenizer (Llama, Mistral), or the Metaspace words.
        private IEnumerable<(int Index, int Length)> PreTokenize(string normalized)
        {
            if (normalized.Length == 0)
                yield break;

            if (_pipeline?.SplitStages is { Count: > 0 } stages)
            {
                var spans = new List<(int Index, int Length)> { (0, normalized.Length) };
                foreach (var stage in stages)
                {
                    var next = new List<(int Index, int Length)>();
                    foreach (var span in spans)
                        stage.Apply(normalized, span.Index, span.Length, next);
                    spans = next;
                }
                foreach (var span in spans)
                    yield return span;
                yield break;
            }

            var mode = _pipeline?.PreTokenization ?? BpePreTokenization.Regex;
            if (mode == BpePreTokenization.WholeText)
            {
                yield return (0, normalized.Length);
                yield break;
            }

            if (mode == BpePreTokenization.MetaspaceSplit)
            {
                string replacement = _pipeline?.MetaspaceReplacement ?? "\u2581";
                int wordStart = 0;
                while (wordStart < normalized.Length)
                {
                    int next = replacement.Length == 0
                        ? -1
                        : normalized.IndexOf(replacement, wordStart + 1, StringComparison.Ordinal);
                    int wordEnd = next < 0 ? normalized.Length : next;
                    yield return (wordStart, wordEnd - wordStart);
                    wordStart = wordEnd;
                }

                yield break;
            }

            foreach (Match m in _patternRegex.Matches(normalized))
            {
                if (m.Length > 0)
                    yield return (m.Index, m.Length);
            }
        }

        // Byte-level BPE maps each pre-token into the GPT-2 byte alphabet before merging, so the symbols and merges
        // share the same space as the vocabulary.
        private void EncodeByteLevelWord(
            string rawWord, int wordIndex, AlignedText? aligned, string fullText,
            List<string> tokens, List<(int Start, int End)>? offsets)
        {
            var pieces = GetBpe(ToByteLevel(rawWord));
            if (offsets is null || aligned is null)
            {
                tokens.AddRange(pieces);
                return;
            }

            // The character range of rawWord each UTF-8 byte belongs to.
            int byteCount = Encoding.UTF8.GetByteCount(rawWord);
            var byteCharStart = new int[byteCount];
            var byteCharEnd = new int[byteCount];
            int b = 0;
            for (int i = 0; i < rawWord.Length;)
            {
                int n = char.IsHighSurrogate(rawWord[i]) && i + 1 < rawWord.Length && char.IsLowSurrogate(rawWord[i + 1]) ? 2 : 1;
                int count = Encoding.UTF8.GetByteCount(rawWord.Substring(i, n));
                for (int k = 0; k < count && b < byteCount; k++, b++)
                {
                    byteCharStart[b] = i;
                    byteCharEnd[b] = i + n;
                }

                i += n;
            }

            int pos = 0;
            foreach (var piece in pieces)
            {
                tokens.Add(piece);
                int first = Math.Min(pos, byteCount - 1);
                int lastByte = Math.Min(pos + piece.Length - 1, byteCount - 1);
                offsets.Add(MapOffsets(aligned, wordIndex + byteCharStart[first], wordIndex + byteCharEnd[lastByte], fullText));
                pos += piece.Length;
            }
        }

        // Character-level BPE merges directly. With a tokenizer.json, a piece the vocabulary lacks becomes its
        // <0xNN> byte pieces (byte_fallback) or the unknown token, consecutive unknowns fusing (fuse_unk).
        private void EncodeCharacterWord(
            string rawWord, int wordIndex, AlignedText? aligned, string fullText,
            List<string> tokens, List<(int Start, int End)>? offsets)
        {
            var pieces = GetBpe(rawWord);
            var pipeline = _pipeline;
            bool lastWasUnknown = false;
            int pos = 0;
            foreach (var piece in pieces)
            {
                int start = pos;
                // A suffix belongs to the last symbol, without consuming any source characters.
                pos = Math.Min(rawWord.Length, pos + piece.Length);
                var offset = offsets is null || aligned is null
                    ? (0, 0)
                    : MapOffsets(aligned, wordIndex + start, wordIndex + pos, fullText);

                if (pipeline is not null && !Vocabulary.ContainsToken(piece))
                {
                    if (pipeline.ByteFallback)
                    {
                        var byteTokens = Encoding.UTF8.GetBytes(piece)
                            .Select(value => "<0x" + value.ToString("X2", System.Globalization.CultureInfo.InvariantCulture) + ">")
                            .ToList();
                        if (byteTokens.All(Vocabulary.ContainsToken))
                        {
                            foreach (var byteToken in byteTokens)
                            {
                                tokens.Add(byteToken);
                                offsets?.Add(offset);
                            }

                            lastWasUnknown = false;
                            continue;
                        }
                    }

                    // An unknown symbol is the model's unk_token (as the tokenizers BPE model emits); with fuse_unk a
                    // run of unknowns is one unk_token whose span grows. Its raw text is never kept, so it cannot
                    // resolve to an unrelated vocabulary entry.
                    if (pipeline.FuseUnknown && lastWasUnknown && tokens.Count > 0)
                    {
                        if (offsets is not null && offsets.Count > 0)
                            offsets[offsets.Count - 1] = (offsets[offsets.Count - 1].Start, offset.Item2);
                        continue;
                    }

                    tokens.Add(SpecialTokens.UnkToken);
                    offsets?.Add(offset);
                    lastWasUnknown = true;
                    continue;
                }

                tokens.Add(piece);
                offsets?.Add(offset);
                lastWasUnknown = false;
            }
        }

        // Maps a normalized range [start, end) back to the original text; trim_offsets drops the whitespace a token
        // carries (RoBERTa reports "Ġworld" as the word only).
        private (int Start, int End) MapOffsets(AlignedText aligned, int start, int end, string fullText)
        {
            if (aligned.Text.Length == 0 || end <= start)
                return (0, 0);

            int originalStart = aligned.Start[start];
            int originalEnd = Math.Max(originalStart, aligned.End[end - 1]);
            if (_pipeline?.TrimOffsets == true)
            {
                while (originalStart < originalEnd && char.IsWhiteSpace(fullText[originalStart]))
                    originalStart++;
                while (originalEnd > originalStart && char.IsWhiteSpace(fullText[originalEnd - 1]))
                    originalEnd--;
            }

            return (originalStart, originalEnd);
        }

        private List<string> GetBpe(string word)
        {
            if (_cache.TryGetValue(word, out var cachedTokens))
                return cachedTokens;

            var bpeTokens = BpeEncode(word);
            _cache[word] = bpeTokens;
            return bpeTokens;
        }

        /// <summary>
        /// Applies BPE encoding to a word.
        /// </summary>
        private List<string> BpeEncode(string word)
        {
            if (word.Length == 0)
                return new List<string>();

            // Start with character-level tokens. A tokenizer.json model starts from Unicode characters, so a
            // surrogate pair is one symbol (as in Hugging Face) and byte fallback sees the whole character.
            var tokens = new List<string>(word.Length);
            for (int i = 0; i < word.Length;)
            {
                int n = _pipeline is not null && char.IsHighSurrogate(word[i]) && i + 1 < word.Length && char.IsLowSurrogate(word[i + 1]) ? 2 : 1;
                tokens.Add(word.Substring(i, n));
                i += n;
            }

            // CLIP's merge table and vocabulary distinguish word-final symbols (e.g. "a</w>").
            if (_pipeline?.EndOfWordSuffix is { Length: > 0 } suffix)
                tokens[tokens.Count - 1] += suffix;

            while (tokens.Count > 1)
            {
                // Find the best pair to merge
                var bestPair = ((string, string)?)null;
                var bestRank = int.MaxValue;

                for (int i = 0; i < tokens.Count - 1; i++)
                {
                    var pair = (tokens[i], tokens[i + 1]);
                    if (_bpeMerges.TryGetValue(pair, out var rank) && rank < bestRank)
                    {
                        bestPair = pair;
                        bestRank = rank;
                    }
                }

                if (bestPair == null)
                    break;

                // Merge the best pair
                var newTokens = new List<string>();
                int j = 0;
                while (j < tokens.Count)
                {
                    if (j < tokens.Count - 1 && tokens[j] == bestPair.Value.Item1 && tokens[j + 1] == bestPair.Value.Item2)
                    {
                        newTokens.Add(bestPair.Value.Item1 + bestPair.Value.Item2);
                        j += 2;
                    }
                    else
                    {
                        newTokens.Add(tokens[j]);
                        j++;
                    }
                }
                tokens = newTokens;
            }

            return tokens;
        }

        /// <summary>
        /// Causal-LM special-token policy: optionally prepend a single BOS, and never append EOS or add
        /// BERT-style [CLS]/[SEP]. This overrides the base BERT behavior, which would wrap a decoder prompt
        /// in out-of-vocabulary tokens and corrupt generation.
        /// </summary>
        protected override List<string> AddSpecialTokensToSequence(List<string> tokens)
        {
            // A tokenizer.json post-processor (RobertaProcessing / BertProcessing cls + sep, or the TemplateProcessing
            // "single" template) decides the specials around the sequence, as in Hugging Face.
            if (_pipeline?.PostProcessorPrefix is { } prefix && _pipeline.PostProcessorSuffix is { } suffix)
            {
                var wrapped = new List<string>(prefix.Count + tokens.Count + suffix.Count);
                wrapped.AddRange(prefix);
                wrapped.AddRange(tokens);
                wrapped.AddRange(suffix);
                return wrapped;
            }

            if (_addBosToken && !string.IsNullOrEmpty(_bosToken))
            {
                var withBos = new List<string>(tokens.Count + 1) { (_bosToken ?? throw new InvalidOperationException("_bosToken is null where it is required.")) };
                withBos.AddRange(tokens);
                return withBos;
            }

            // No BOS to add: defer to the base policy, which prepends/appends any configured Cls/Sep tokens.
            // Decoder tokenizers (e.g. from GGUF) leave those empty, so nothing is added; CLIP and similar
            // keep their start/end tokens.
            return base.AddSpecialTokensToSequence(tokens);
        }

        /// <summary>
        /// Cleans up tokens and converts them back to text.
        /// </summary>
        protected override string CleanupTokens(List<string> tokens)
        {
            if (tokens == null || tokens.Count == 0)
                return string.Empty;

            var text = JoinTokens(tokens);
            // The marker stands for the space the pre-tokenizer dropped. Hugging Face's CLIPTokenizer replaces it after the
            // file's decoders; for any other tokenizer the file's decoders alone decide.
            return _pipeline is { EndOfWordSuffix: { Length: > 0 } suffix } pipeline
                && (pipeline.DecodesAsClip || pipeline.Decoders is not { Count: > 0 }) && text.Contains(suffix)
                ? text.Replace(suffix, " ").Trim()
                : text;
        }

        private string JoinTokens(List<string> tokens)
        {
            // The tokenizer.json decoders run in order whenever the file has any (e.g. Llama's Replace "\u2581" -> " ",
            // ByteFallback, Fuse, Strip; GPT-2's ByteLevel; or a ByteLevel followed by a Replace).
            if (_pipeline?.Decoders is { Count: > 0 } decoders)
                return TokenDecoderStep.Decode(tokens, decoders);

            if (!_byteLevel)
            {
                return string.Join("", tokens);
            }

            // Byte-level: the concatenated token text is in the GPT-2 byte alphabet. Map every character back
            // to its byte and UTF-8-decode the result, so multi-byte characters that BPE split across tokens
            // are reassembled correctly (an exact inverse of ToByteLevel). Characters outside the alphabet
            // (e.g. an un-skipped special token) fall back to their own UTF-8 bytes.
            var decoder = _byteDecoder
                ?? throw new InvalidOperationException("Byte-level decoder is not initialized.");
            var bytes = new List<byte>(tokens.Sum(t => t.Length));
            foreach (var token in tokens)
            {
                foreach (var c in token)
                {
                    if (decoder.TryGetValue(c, out var b))
                    {
                        bytes.Add(b);
                    }
                    else
                    {
                        bytes.AddRange(Encoding.UTF8.GetBytes(c.ToString()));
                    }
                }
            }

            return Encoding.UTF8.GetString(bytes.ToArray());
        }
    }
}
