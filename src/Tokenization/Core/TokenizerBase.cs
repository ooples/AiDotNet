using System;
using System.Collections.Generic;
using System.Linq;
#if NET8_0_OR_GREATER
using System.Runtime.InteropServices;
#endif
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Validation;

namespace AiDotNet.Tokenization.Core
{
    /// <summary>
    /// Base class for tokenizers providing common functionality.
    /// </summary>
    public abstract class TokenizerBase : ITokenizer
    {
        private static readonly EncodingOptions DefaultEncodingOptions = new EncodingOptions();
        /// <summary>
        /// Gets the vocabulary.
        /// </summary>
        public IVocabulary Vocabulary { get; protected set; }

        /// <summary>
        /// Gets the special tokens.
        /// </summary>
        public SpecialTokens SpecialTokens { get; protected set; }

        /// <summary>The published files this tokenizer was read from, so that a model can store it; null when it was built
        /// from a vocabulary.</summary>
        internal TokenizerFiles? Files { get; set; }

        /// <summary>
        /// Gets the vocabulary size.
        /// </summary>
        public int VocabularySize => Vocabulary.Size;

        /// <summary>
        /// Initializes a new instance of the TokenizerBase class.
        /// </summary>
        protected TokenizerBase(IVocabulary vocabulary, SpecialTokens specialTokens)
        {
            Guard.NotNull(vocabulary);
            Vocabulary = vocabulary;
            Guard.NotNull(specialTokens);
            SpecialTokens = specialTokens;
        }

        /// <summary>
        /// Encodes text into tokens.
        /// </summary>
        public virtual TokenizationResult Encode(string text, EncodingOptions? options = null)
        {
            options ??= DefaultEncodingOptions;

            if (text is null || (text.Length == 0 && !EncodesEmptyText))
                return new TokenizationResult();

            // Tokenize the text. Empty text has no content tokens but still gets its special-token template (and
            // padding), as Hugging Face encodes "" to [CLS] [SEP] for BERT.
            var tokens = text.Length == 0 ? new List<string>() : Tokenize(text);

            // Character offsets of the content tokens into the original text, computed before truncation so they
            // stay paired with their tokens.
            List<(int Start, int End)>? offsets = null;
            if (options.ReturnOffsets)
            {
                offsets = text.Length == 0 ? new List<(int Start, int End)>() : ComputeTokenOffsets(text, tokens);
                if (offsets.Count != tokens.Count)
                    offsets = AlignTokensToText(text, tokens);
            }

            // Truncate BEFORE adding special tokens to preserve them
            if (options.Truncation && options.MaxLength.HasValue)
            {
                // Reserve exactly the positions the special tokens will take
                var reservedSpace = options.AddSpecialTokens ? SpecialTokensAddedCount : 0;
                var maxContentLength = options.MaxLength.Value - reservedSpace;

                // As the tokenizers library (TruncationError::MaxLengthTooLow): a limit that cannot hold the special
                // tokens themselves is rejected rather than returning a sequence longer than MaxLength.
                if (maxContentLength < 0)
                    throw new ArgumentException(
                        $"MaxLength {options.MaxLength.Value} is smaller than the {reservedSpace} special tokens this "
                        + "tokenizer adds; raise MaxLength or set AddSpecialTokens = false.",
                        nameof(options));

                if (tokens.Count > maxContentLength)
                {
                    tokens = TruncateSequence(tokens, maxContentLength, options.TruncationSide);
                    if (offsets is not null)
                    {
                        offsets = options.TruncationSide == "left"
                            ? offsets.Skip(Math.Max(0, offsets.Count - tokens.Count)).ToList()
                            : offsets.Take(tokens.Count).ToList();
                    }
                }
            }

            // Add special tokens if requested (after truncation to preserve them)
            if (options.AddSpecialTokens)
            {
                var content = tokens;
                tokens = AddSpecialTokensToSequence(content);
                if (offsets is not null)
                    offsets = PlaceContentOffsets(text, content, offsets, tokens);
            }

            // Convert tokens to IDs
            var tokenIds = ConvertTokensToIds(tokens);
            int contentLength = tokenIds.Count;
            int paddingLength = 0;
            bool padRight = true;

            // Pad if necessary without allocating intermediate LINQ lists
            if (options.Padding && options.MaxLength.HasValue)
            {
                paddingLength = options.MaxLength.Value - contentLength;
                if (paddingLength > 0)
                {
                    int finalLength = options.MaxLength.Value;
                    var padToken = SpecialTokens.PadToken;
                    var padTokenId = Vocabulary.GetTokenId(padToken);
                    padRight = options.PaddingSide == "right";

                    if (padRight)
                    {
                        if (tokenIds.Capacity < finalLength)
                            tokenIds.Capacity = finalLength;
                        if (tokens.Capacity < finalLength)
                            tokens.Capacity = finalLength;
                        if (offsets is not null && offsets.Capacity < finalLength)
                            offsets.Capacity = finalLength;

                        for (int i = 0; i < paddingLength; i++)
                        {
                            tokenIds.Add(padTokenId);
                            tokens.Add(padToken);
                            offsets?.Add((0, 0));
                        }
                    }
                    else
                    {
                        var paddedIds = new List<int>(finalLength);
                        var paddedTokens = new List<string>(finalLength);
                        var paddedOffsets = offsets is not null ? new List<(int Start, int End)>(finalLength) : null;
                        for (int i = 0; i < paddingLength; i++)
                        {
                            paddedIds.Add(padTokenId);
                            paddedTokens.Add(padToken);
                            paddedOffsets?.Add((0, 0));
                        }
                        paddedIds.AddRange(tokenIds);
                        paddedTokens.AddRange(tokens);
                        tokenIds = paddedIds;
                        tokens = paddedTokens;
                        if (paddedOffsets is not null && offsets is not null)
                        {
                            paddedOffsets.AddRange(offsets);
                            offsets = paddedOffsets;
                        }
                    }
                }
                else
                {
                    paddingLength = 0;
                }
            }

            int totalLength = tokenIds.Count;
            var result = new TokenizationResult
            {
                Tokens = tokens,
                TokenIds = tokenIds,
                AttentionMask = options.ReturnAttentionMask
                    ? CreateAttentionMask(contentLength, paddingLength, padRight)
                    : new List<int>(),
                Offsets = offsets ?? new List<(int Start, int End)>()
            };

            if (options.ReturnTokenTypeIds)
            {
                result.TokenTypeIds = CreateRepeatedIntList(0, totalLength);
            }

            if (options.ReturnPositionIds)
            {
                result.PositionIds = CreateRangeIntList(totalLength);
            }

            return result;
        }

        // Lays the content offsets into the special-token template: every token the template adds gets (0, 0), as
        // Hugging Face reports for special tokens. Where the content sits in the template is learned from the
        // template itself (a sentinel run through AddSpecialTokensToSequence), never by matching token strings, so
        // input that contains a special token's text ("<s>") keeps its own span.
        private List<(int Start, int End)> PlaceContentOffsets(
            string text, List<string> content, List<(int Start, int End)> contentOffsets, List<string> withSpecials)
        {
            const string Sentinel = "\uE000\uE001offset-sentinel\uE001\uE000";
            var probe = AddSpecialTokensToSequence(new List<string> { Sentinel });
            int prefix = probe.IndexOf(Sentinel);
            int added = probe.Count - 1;
            if (prefix >= 0 && withSpecials.Count == content.Count + added)
            {
                var placed = new List<(int Start, int End)>(withSpecials.Count);
                placed.AddRange(Enumerable.Repeat((0, 0), prefix));
                placed.AddRange(contentOffsets);
                placed.AddRange(Enumerable.Repeat((0, 0), added - prefix));
                return placed;
            }

            // A template that rewrites the content (e.g. T5 does not append a second </s>) is re-aligned whole.
            return AlignTokensToText(text, withSpecials);
        }

        private static List<int> CreateAttentionMask(int contentLength, int paddingLength, bool padRight)
        {
            int totalLength = contentLength + paddingLength;
            var mask = new List<int>(totalLength);
#if NET8_0_OR_GREATER
            CollectionsMarshal.SetCount(mask, totalLength);
            var span = CollectionsMarshal.AsSpan(mask);
            if (paddingLength == 0)
            {
                span.Fill(1);
            }
            else if (padRight)
            {
                span.Slice(0, contentLength).Fill(1);
                span.Slice(contentLength, paddingLength).Clear();
            }
            else
            {
                span.Slice(0, paddingLength).Clear();
                span.Slice(paddingLength, contentLength).Fill(1);
            }
#else
            if (padRight)
            {
                for (int i = 0; i < contentLength; i++) mask.Add(1);
                for (int i = 0; i < paddingLength; i++) mask.Add(0);
            }
            else
            {
                for (int i = 0; i < paddingLength; i++) mask.Add(0);
                for (int i = 0; i < contentLength; i++) mask.Add(1);
            }
#endif
            return mask;
        }

        private static List<int> CreateRepeatedIntList(int value, int count)
        {
            var list = new List<int>(count);
#if NET8_0_OR_GREATER
            CollectionsMarshal.SetCount(list, count);
            CollectionsMarshal.AsSpan(list).Fill(value);
#else
            for (int i = 0; i < count; i++) list.Add(value);
#endif
            return list;
        }

        private static List<int> CreateRangeIntList(int count)
        {
            var list = new List<int>(count);
#if NET8_0_OR_GREATER
            CollectionsMarshal.SetCount(list, count);
            var span = CollectionsMarshal.AsSpan(list);
            for (int i = 0; i < span.Length; i++) span[i] = i;
#else
            for (int i = 0; i < count; i++) list.Add(i);
#endif
            return list;
        }

        /// <summary>
        /// Encodes multiple texts into tokens.
        /// </summary>
        public virtual List<TokenizationResult> EncodeBatch(List<string> texts, EncodingOptions? options = null)
        {
            // Pass the caller's options through unchanged (null included): resolving null to the shared static
            // defaults here would hand that mutable instance to Encode overrides.
            var results = new List<TokenizationResult>(texts.Count);
            for (int i = 0; i < texts.Count; i++)
            {
                results.Add(Encode(texts[i], options));
            }
            return results;
        }

        /// <summary>
        /// Gets the number of positions <see cref="AddSpecialTokensToSequence"/> adds, which truncation reserves so the
        /// complete sequence fits <see cref="EncodingOptions.MaxLength"/>. The default counts the tokens
        /// <see cref="AddSpecialTokensToSequence"/> adds to an empty sequence (two for <c>[CLS]</c> and <c>[SEP]</c>,
        /// none for GPT-2, one for a BOS-only Llama), as Hugging Face's <c>num_special_tokens_to_add</c> does.
        /// </summary>
        protected virtual int SpecialTokensAddedCount => AddSpecialTokensToSequence(new List<string>()).Count;

        /// <summary>
        /// Gets whether empty text is encoded with its special tokens (and padding), as Hugging Face encodes
        /// <c>""</c> to its special-token template (<c>[CLS] [SEP]</c> for BERT, <c>&lt;/s&gt;</c> for T5). The default
        /// is <c>true</c>; a tokenizer that returns an empty result for empty text overrides it with <c>false</c>.
        /// </summary>
        protected virtual bool EncodesEmptyText => true;

        /// <summary>
        /// Computes the character offsets (<c>[Start, End)</c> into <paramref name="text"/>) of the tokens
        /// <see cref="Tokenize"/> returned for it. The default aligns each token's surface text
        /// (<see cref="GetOffsetSurface"/>) with the text; tokenizers that know their exact alignment override it.
        /// </summary>
        private protected virtual List<(int Start, int End)> ComputeTokenOffsets(string text, List<string> tokens)
            => AlignTokensToText(text, tokens);

        /// <summary>
        /// Gets the text a token stands for in the input, for offset alignment: the token itself, with the
        /// SentencePiece word-boundary marker read as a space and an ASCII <c>&lt;0xNN&gt;</c> byte piece read as its
        /// character.
        /// </summary>
        private protected virtual string GetOffsetSurface(string token)
        {
            if (token.Length == 6 && token.StartsWith("<0x", StringComparison.Ordinal) && token[5] == '>'
                && int.TryParse(token.Substring(3, 2), System.Globalization.NumberStyles.HexNumber,
                    System.Globalization.CultureInfo.InvariantCulture, out int value))
            {
                return value < 0x80 ? ((char)value).ToString() : string.Empty;
            }

            return token.Replace('\u2581', ' ');
        }

        /// <summary>
        /// Aligns tokens with the text they came from, left to right: each token's surface is matched (ignoring case
        /// and diacritics, as uncased tokenizers normalize) at the current position, after any whitespace the
        /// tokenizer dropped, or at its next occurrence. A token that cannot be found gets an empty span.
        /// </summary>
        private protected List<(int Start, int End)> AlignTokensToText(string text, IReadOnlyList<string> tokens)
        {
            var folded = new System.Text.StringBuilder(text.Length);
            var origin = new List<int>(text.Length);
            for (int i = 0; i < text.Length; i++)
            {
                foreach (char c in FoldForOffsets(text[i]))
                {
                    folded.Append(c);
                    origin.Add(i);
                }
            }

            string haystack = folded.ToString();
            var offsets = new List<(int Start, int End)>(tokens.Count);
            int cursor = 0;

            // An unknown token stands for input the vocabulary could not cover, so its text cannot be matched: it
            // spans from where it starts to where the next token is found, bounded by the end of its word.
            int pendingIndex = -1;
            int pendingStart = 0;
            string unk = SpecialTokens.UnkToken ?? string.Empty;

            int SkipWhitespace(int position)
            {
                while (position < haystack.Length && char.IsWhiteSpace(haystack[position]))
                    position++;
                return position;
            }

            (int Start, int End) TokenSpan(int start, int endExclusive)
            {
                int originalEnd = origin[endExclusive - 1] + 1;
                // Characters the folding removed (combining accents) belong to the token they follow.
                while (originalEnd < text.Length && FoldForOffsets(text[originalEnd]).Length == 0)
                    originalEnd++;
                return (origin[start], originalEnd);
            }

            void ClosePending(int limit)
            {
                if (pendingIndex < 0)
                    return;

                int end = pendingStart;
                while (end < limit && end < haystack.Length && !char.IsWhiteSpace(haystack[end]))
                    end++;
                offsets[pendingIndex] = end > pendingStart
                    ? TokenSpan(pendingStart, end)
                    : (pendingStart < origin.Count ? (origin[pendingStart], origin[pendingStart]) : (text.Length, text.Length));
                cursor = Math.Max(cursor, end);
                pendingIndex = -1;
            }

            foreach (var token in tokens)
            {
                if (unk.Length > 0 && string.Equals(token, unk, StringComparison.Ordinal))
                {
                    ClosePending(haystack.Length);
                    pendingIndex = offsets.Count;
                    pendingStart = SkipWhitespace(cursor);
                    cursor = pendingStart;
                    offsets.Add((0, 0));
                    continue;
                }

                var surfaceBuilder = new System.Text.StringBuilder();
                foreach (char c in GetOffsetSurface(token ?? string.Empty))
                    surfaceBuilder.Append(FoldForOffsets(c));
                string surface = surfaceBuilder.ToString();
                string trimmed = surface.TrimStart();

                // After an unknown token, this token is searched past the unknown's first character.
                int searchFrom = pendingIndex >= 0 ? Math.Min(haystack.Length, pendingStart + 1) : cursor;
                int start = -1;
                int length = 0;
                if (pendingIndex < 0 && surface.Length > 0 && MatchesAt(haystack, surface, cursor))
                {
                    start = cursor;
                    length = surface.Length;
                }
                else if (trimmed.Length > 0)
                {
                    int p = SkipWhitespace(searchFrom);
                    if (pendingIndex < 0 && MatchesAt(haystack, trimmed, p))
                    {
                        start = p;
                        length = trimmed.Length;
                    }
                    else
                    {
                        int found = haystack.IndexOf(trimmed, searchFrom, StringComparison.Ordinal);
                        if (found >= 0)
                        {
                            start = found;
                            length = trimmed.Length;
                        }
                    }
                }

                if (start < 0)
                {
                    ClosePending(haystack.Length);
                    int at = cursor < origin.Count ? origin[cursor] : text.Length;
                    offsets.Add((at, at));
                    continue;
                }

                ClosePending(start);
                offsets.Add(TokenSpan(start, start + length));
                cursor = start + length;
            }

            ClosePending(haystack.Length);
            return offsets;
        }

        private static bool MatchesAt(string haystack, string needle, int position)
            => position + needle.Length <= haystack.Length
               && string.CompareOrdinal(haystack, position, needle, 0, needle.Length) == 0;

        // Lowercase with diacritics removed, so a token from an uncased / accent-stripping normalizer still matches
        // the original text it came from.
        private static string FoldForOffsets(char c)
        {
            // A lone surrogate half (one UTF-16 unit of an astral character) cannot be normalized; it folds to itself.
            if (char.IsSurrogate(c))
                return c.ToString();

            var decomposed = char.ToLowerInvariant(c).ToString().Normalize(System.Text.NormalizationForm.FormD);
            var result = new System.Text.StringBuilder(decomposed.Length);
            foreach (char d in decomposed)
            {
                if (System.Globalization.CharUnicodeInfo.GetUnicodeCategory(d) != System.Globalization.UnicodeCategory.NonSpacingMark)
                    result.Append(d);
            }

            return result.ToString();
        }

        /// <summary>
        /// Decodes token IDs back into text.
        /// </summary>
        public virtual string Decode(List<int> tokenIds, bool skipSpecialTokens = true)
        {
            if (tokenIds == null || tokenIds.Count == 0)
                return string.Empty;

            var tokens = ConvertIdsToTokens(tokenIds);

            if (skipSpecialTokens)
            {
                RemoveSpecialTokensInPlace(tokens, SpecialTokens);
            }

            return CleanupTokens(tokens);
        }

        private static void RemoveSpecialTokensInPlace(List<string> tokens, SpecialTokens specialTokens)
        {
            int count = tokens.Count;
            if (count == 0)
                return;

            var unk = specialTokens.UnkToken;
            var pad = specialTokens.PadToken;
            var cls = specialTokens.ClsToken;
            var sep = specialTokens.SepToken;
            var mask = specialTokens.MaskToken;
            var bos = specialTokens.BosToken;
            var eos = specialTokens.EosToken;
            var additional = specialTokens.AdditionalSpecialTokens;

            int write = 0;
            if (additional is null || additional.Count == 0)
            {
                // Common case: compare directly against the 7 core special-token fields
                // without allocating a List, HashSet, or Predicate delegate per Decode call.
                for (int i = 0; i < count; i++)
                {
                    var token = tokens[i];
                    if (!IsCoreSpecialToken(token, unk, pad, cls, sep, mask, bos, eos))
                    {
                        tokens[write++] = token;
                    }
                }
            }
            else
            {
                var additionalSet = new HashSet<string>(additional);
                for (int i = 0; i < count; i++)
                {
                    var token = tokens[i];
                    if (!IsCoreSpecialToken(token, unk, pad, cls, sep, mask, bos, eos) && !additionalSet.Contains(token))
                    {
                        tokens[write++] = token;
                    }
                }
            }

            if (write < count)
            {
                tokens.RemoveRange(write, count - write);
            }
        }

        private static bool IsCoreSpecialToken(
            string token,
            string unk,
            string pad,
            string cls,
            string sep,
            string mask,
            string bos,
            string eos)
        {
            if (string.IsNullOrEmpty(token))
                return false;

            return string.Equals(token, unk, StringComparison.Ordinal)
                || string.Equals(token, pad, StringComparison.Ordinal)
                || string.Equals(token, cls, StringComparison.Ordinal)
                || string.Equals(token, sep, StringComparison.Ordinal)
                || string.Equals(token, mask, StringComparison.Ordinal)
                || string.Equals(token, bos, StringComparison.Ordinal)
                || string.Equals(token, eos, StringComparison.Ordinal);
        }

        /// <summary>
        /// Decodes multiple sequences of token IDs back into text.
        /// </summary>
        public virtual List<string> DecodeBatch(List<List<int>> tokenIdsBatch, bool skipSpecialTokens = true)
        {
            var results = new List<string>(tokenIdsBatch.Count);
            for (int i = 0; i < tokenIdsBatch.Count; i++)
            {
                results.Add(Decode(tokenIdsBatch[i], skipSpecialTokens));
            }
            return results;
        }

        /// <summary>
        /// Tokenizes text into subword tokens (must be implemented by derived classes).
        /// </summary>
        public abstract List<string> Tokenize(string text);

        /// <summary>
        /// Converts tokens to token IDs.
        /// </summary>
        public virtual List<int> ConvertTokensToIds(List<string> tokens)
        {
            var vocab = Vocabulary;
            var result = new List<int>(tokens.Count);
            for (int i = 0; i < tokens.Count; i++)
            {
                result.Add(vocab.GetTokenId(tokens[i]));
            }
            return result;
        }

        /// <summary>
        /// Converts token IDs to tokens.
        /// </summary>
        public virtual List<string> ConvertIdsToTokens(List<int> ids)
        {
            var vocab = Vocabulary;
            var unk = SpecialTokens.UnkToken;
            var result = new List<string>(ids.Count);
            for (int i = 0; i < ids.Count; i++)
            {
                result.Add(vocab.GetToken(ids[i]) ?? unk);
            }
            return result;
        }

        /// <summary>
        /// Adds special tokens to a sequence.
        /// </summary>
        protected virtual List<string> AddSpecialTokensToSequence(List<string> tokens)
        {
            bool hasCls = !string.IsNullOrEmpty(SpecialTokens.ClsToken);
            bool hasSep = !string.IsNullOrEmpty(SpecialTokens.SepToken);
            var result = new List<string>(tokens.Count + (hasCls ? 1 : 0) + (hasSep ? 1 : 0));

            if (hasCls)
                result.Add(SpecialTokens.ClsToken);

            result.AddRange(tokens);

            if (hasSep)
                result.Add(SpecialTokens.SepToken);

            return result;
        }

        /// <summary>
        /// Truncates a sequence to a maximum length.
        /// </summary>
        protected virtual List<string> TruncateSequence(List<string> tokens, int maxLength, string side)
        {
            if (tokens.Count <= maxLength)
                return tokens;

            if (maxLength <= 0)
                return new List<string>();

            return side == "left"
                ? tokens.GetRange(tokens.Count - maxLength, maxLength)
                : tokens.GetRange(0, maxLength);
        }

        /// <summary>
        /// Cleans up tokens and converts them back to text (must be implemented by derived classes).
        /// </summary>
        protected abstract string CleanupTokens(List<string> tokens);
    }
}
