using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

namespace AiDotNet.Tokenization.Core
{
    /// <summary>
    /// Text with, for every character, the <c>[Start, End)</c> range of the original input it came from, as the
    /// Hugging Face <c>tokenizers</c> <c>NormalizedString</c> keeps it, so offsets survive normalization.
    /// </summary>
    internal sealed class AlignedText
    {
        internal AlignedText(string text, int[] start, int[] end)
        {
            Text = text;
            Start = start;
            End = end;
        }

        internal string Text { get; }

        internal int[] Start { get; }

        internal int[] End { get; }

        /// <summary>Wraps a span of the original text that begins at <paramref name="offset"/>.</summary>
        internal static AlignedText FromOriginal(string text, int offset)
        {
            var start = new int[text.Length];
            var end = new int[text.Length];
            for (int i = 0; i < text.Length; i++)
            {
                start[i] = offset + i;
                end[i] = offset + i + 1;
            }

            return new AlignedText(text, start, end);
        }

        // Accumulates characters with their alignment.
        internal sealed class Builder
        {
            private readonly StringBuilder _text = new StringBuilder();
            private readonly List<int> _start = new List<int>();
            private readonly List<int> _end = new List<int>();

            internal void Append(char c, int start, int end)
            {
                _text.Append(c);
                _start.Add(start);
                _end.Add(end);
            }

            internal void Append(string s, int start, int end)
            {
                foreach (char c in s)
                    Append(c, start, end);
            }

            internal AlignedText Build() => new AlignedText(_text.ToString(), _start.ToArray(), _end.ToArray());
        }
    }

    /// <summary>One <c>normalizer</c> (or text-rewriting pre-tokenizer) stage of a tokenizer.json.</summary>
    internal abstract class TextNormalizerStep
    {
        /// <param name="text">The aligned text of one segment (the text between added tokens).</param>
        /// <param name="isFirstSegment">Whether the segment starts the input (for <c>prepend_scheme: first</c>).</param>
        internal abstract AlignedText Apply(AlignedText text, bool isFirstSegment);
    }

    /// <summary><c>Prepend</c>: puts a string before a non-empty text; the new characters take the alignment of the
    /// first character, as <c>NormalizedString::prepend</c> does.</summary>
    internal sealed class PrependNormalizer : TextNormalizerStep
    {
        private readonly string _prefix;
        private readonly bool _onlyIfMissing;
        private readonly bool _firstSegmentOnly;

        internal PrependNormalizer(string prefix, bool onlyIfMissing = false, bool firstSegmentOnly = false)
        {
            _prefix = prefix;
            _onlyIfMissing = onlyIfMissing;
            _firstSegmentOnly = firstSegmentOnly;
        }

        internal override AlignedText Apply(AlignedText text, bool isFirstSegment)
        {
            if (text.Text.Length == 0 || _prefix.Length == 0 || (_firstSegmentOnly && !isFirstSegment))
                return text;
            if (_onlyIfMissing && text.Text.StartsWith(_prefix, StringComparison.Ordinal))
                return text;

            var builder = new AlignedText.Builder();
            builder.Append(_prefix, text.Start[0], text.End[0]);
            for (int i = 0; i < text.Text.Length; i++)
                builder.Append(text.Text[i], text.Start[i], text.End[i]);
            return builder.Build();
        }
    }

    /// <summary><c>Replace</c>: replaces every match of a literal string or a regex; each replacement character
    /// takes the alignment of the whole match.</summary>
    internal sealed class ReplaceNormalizer : TextNormalizerStep
    {
        private readonly Regex _pattern;
        private readonly string _content;

        internal ReplaceNormalizer(Regex pattern, string content)
        {
            _pattern = pattern;
            _content = content;
        }

        internal override AlignedText Apply(AlignedText text, bool isFirstSegment)
        {
            var builder = new AlignedText.Builder();
            int last = 0;
            foreach (Match match in _pattern.Matches(text.Text))
            {
                for (int i = last; i < match.Index; i++)
                    builder.Append(text.Text[i], text.Start[i], text.End[i]);

                if (match.Length == 0)
                {
                    // An empty match is an insertion at a boundary: it takes the empty span at that boundary.
                    int at = match.Index < text.Text.Length
                        ? text.Start[match.Index]
                        : (text.Text.Length > 0 ? text.End[text.Text.Length - 1] : 0);
                    builder.Append(_content, at, at);
                }
                else
                {
                    builder.Append(_content, text.Start[match.Index], text.End[match.Index + match.Length - 1]);
                }

                last = match.Index + match.Length;
            }

            for (int i = last; i < text.Text.Length; i++)
                builder.Append(text.Text[i], text.Start[i], text.End[i]);

            return builder.Build();
        }
    }

    /// <summary>
    /// A normalizer that rewrites the text one Unicode scalar value at a time (a surrogate pair is one scalar), every
    /// output UTF-16 unit keeping the alignment of the scalar it came from.
    /// </summary>
    internal abstract class ScalarMapNormalizer : TextNormalizerStep
    {
        /// <summary>The replacement of one scalar (one or two UTF-16 units); empty removes it.</summary>
        protected abstract string Map(string scalar);

        internal override AlignedText Apply(AlignedText text, bool isFirstSegment)
        {
            var builder = new AlignedText.Builder();
            string value = text.Text;
            for (int i = 0; i < value.Length;)
            {
                int n = char.IsHighSurrogate(value[i]) && i + 1 < value.Length && char.IsLowSurrogate(value[i + 1]) ? 2 : 1;
                builder.Append(Map(value.Substring(i, n)), text.Start[i], text.End[i + n - 1]);
                i += n;
            }

            return builder.Build();
        }

        internal static bool IsNonSpacingMark(string scalar)
            => CharUnicodeInfo.GetUnicodeCategory(scalar, 0) == UnicodeCategory.NonSpacingMark;
    }

    /// <summary><c>Lowercase</c>, per scalar value, so supplementary-plane letters (U+10400) are lowercased too.</summary>
    internal sealed class LowercaseNormalizer : ScalarMapNormalizer
    {
        protected override string Map(string scalar)
        {
            // The one letter whose lowercase is always two characters: an i and a combining dot. .NET leaves it as it is.
            if (scalar == "\u0130") return "i\u0307";
            string lower = scalar.ToLowerInvariant();
            if (scalar.Length == 2 && string.Equals(lower, scalar, StringComparison.Ordinal))
            {
                // .NET Framework's invariant casing leaves supplementary-plane letters unchanged; these are all the
                // supplementary uppercase ranges of Unicode with their constant lowercase offsets.
                int cp = char.ConvertToUtf32(scalar, 0);
                int offset = SupplementaryLowercaseOffset(cp);
                if (offset != 0)
                    return char.ConvertFromUtf32(cp + offset);
            }

            return lower.Length == scalar.Length ? lower : scalar;
        }

        private static int SupplementaryLowercaseOffset(int cp)
        {
            if (cp >= 0x10400 && cp <= 0x10427) return 0x28;   // Deseret
            if (cp >= 0x104B0 && cp <= 0x104D3) return 0x28;   // Osage
            if (cp >= 0x10570 && cp <= 0x10595 && cp != 0x1057B && cp != 0x1058B && cp != 0x10593) return 0x27; // Vithkuqi
            if (cp >= 0x10C80 && cp <= 0x10CB2) return 0x40;   // Old Hungarian
            if (cp >= 0x118A0 && cp <= 0x118BF) return 0x20;   // Warang Citi
            if (cp >= 0x16E40 && cp <= 0x16E5F) return 0x20;   // Medefaidrin
            if (cp >= 0x1E900 && cp <= 0x1E921) return 0x22;   // Adlam
            return 0;
        }
    }

    /// <summary><c>StripAccents</c>: removes combining (non-spacing) marks, which an earlier NFD stage separates.</summary>
    internal sealed class StripAccentsNormalizer : ScalarMapNormalizer
    {
        protected override string Map(string scalar) => IsNonSpacingMark(scalar) ? string.Empty : scalar;
    }

    /// <summary><c>Nmt</c>: drops the control characters and maps the whitespace-like characters of the
    /// <c>tokenizers</c> NMT normalizer to a space.</summary>
    internal sealed class NmtNormalizer : ScalarMapNormalizer
    {
        protected override string Map(string scalar)
        {
            if (scalar.Length != 1)
                return scalar;

            int c = scalar[0];
            if ((c >= 0x0001 && c <= 0x0008) || c == 0x000B || (c >= 0x000E && c <= 0x001F) || c == 0x007F
                || c == 0x008F || c == 0x009F)
                return string.Empty;

            if (c == 0x0009 || c == 0x000A || c == 0x000C || c == 0x000D || c == 0x1680 || (c >= 0x200B && c <= 0x200F)
                || c == 0x2028 || c == 0x2029 || c == 0x2581 || c == 0xFEFF || c == 0xFFFD)
                return " ";

            return scalar;
        }
    }

    /// <summary><c>BertNormalizer</c>: <c>clean_text</c> (drop NUL, U+FFFD and control characters, map whitespace to a
    /// space), <c>handle_chinese_chars</c> (surround CJK ideographs with spaces), then accent stripping (after NFD)
    /// and lowercasing, as the <c>tokenizers</c> BertNormalizer does.</summary>
    internal sealed class BertNormalizer : TextNormalizerStep
    {
        private readonly bool _cleanText;
        private readonly bool _handleChineseChars;
        private readonly bool _stripAccents;
        private readonly bool _lowercase;

        internal BertNormalizer(bool cleanText, bool handleChineseChars, bool? stripAccents, bool lowercase)
        {
            _cleanText = cleanText;
            _handleChineseChars = handleChineseChars;
            _stripAccents = stripAccents ?? lowercase;
            _lowercase = lowercase;
        }

        internal override AlignedText Apply(AlignedText text, bool isFirstSegment)
        {
            var current = text;
            if (_cleanText)
                current = new CleanTextStep().Apply(current, isFirstSegment);
            if (_handleChineseChars)
                current = new ChineseCharsStep().Apply(current, isFirstSegment);
            if (_stripAccents)
            {
                current = new UnicodeNormalizer(NormalizationForm.FormD).Apply(current, isFirstSegment);
                current = new StripAccentsNormalizer().Apply(current, isFirstSegment);
            }

            if (_lowercase)
                current = new LowercaseNormalizer().Apply(current, isFirstSegment);
            return current;
        }

        private sealed class CleanTextStep : ScalarMapNormalizer
        {
            protected override string Map(string scalar)
            {
                if (scalar.Length != 1)
                    return scalar;

                char c = scalar[0];
                if (c == '\0' || c == '\uFFFD')
                    return string.Empty;
                if (c == '\t' || c == '\n' || c == '\r')
                    return " ";
                var category = CharUnicodeInfo.GetUnicodeCategory(c);
                if (category == UnicodeCategory.Control || category == UnicodeCategory.Format)
                    return string.Empty;
                return category == UnicodeCategory.SpaceSeparator ? " " : scalar;
            }
        }

        private sealed class ChineseCharsStep : ScalarMapNormalizer
        {
            protected override string Map(string scalar)
            {
                int cp = char.ConvertToUtf32(scalar, 0);
                bool cjk = (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF)
                    || (cp >= 0x20000 && cp <= 0x2A6DF) || (cp >= 0x2A700 && cp <= 0x2B73F)
                    || (cp >= 0x2B740 && cp <= 0x2B81F) || (cp >= 0x2B820 && cp <= 0x2CEAF)
                    || (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F);
                return cjk ? " " + scalar + " " : scalar;
            }
        }
    }

    /// <summary><c>ByteLevel</c> normalizer: every UTF-8 byte of the text becomes its GPT-2 byte-alphabet character.</summary>
    internal sealed class ByteLevelNormalizer : ScalarMapNormalizer
    {
        private static readonly Dictionary<byte, char> Encoder = Algorithms.BpeTokenizer.BuildByteToUnicode();

        protected override string Map(string scalar)
        {
            var bytes = Encoding.UTF8.GetBytes(scalar);
            var chars = new char[bytes.Length];
            for (int i = 0; i < bytes.Length; i++)
                chars[i] = Encoder[bytes[i]];
            return new string(chars);
        }
    }

    /// <summary>
    /// <c>NFC</c> / <c>NFD</c> / <c>NFKC</c> / <c>NFKD</c>. The text is cut before every character that starts a new
    /// composition (anything but a combining mark, a Hangul medial/final jamo or a low surrogate), each piece is
    /// normalized whole and its output keeps the piece's alignment. The cut does not depend on the runtime's
    /// grapheme segmentation, so <c>U+1100 U+1161</c> composes to <c>U+AC00</c> on every target framework.
    /// </summary>
    internal sealed class UnicodeNormalizer : TextNormalizerStep
    {
        private readonly NormalizationForm _form;

        internal UnicodeNormalizer(NormalizationForm form)
        {
            _form = form;
        }

        internal override AlignedText Apply(AlignedText text, bool isFirstSegment)
        {
            // Most text is already normalized; it keeps its alignment unchanged.
            try
            {
                if (text.Text.IsNormalized(_form))
                    return text;
            }
            catch (ArgumentException)
            {
                // An unpaired surrogate: fall through to the per-piece pass, which keeps it as it is.
            }

            var builder = new AlignedText.Builder();
            string value = text.Text;
            int pieceStart = 0;
            for (int i = 1; i <= value.Length; i++)
            {
                if (i < value.Length && !StartsComposition(value, i))
                    continue;

                string piece = value.Substring(pieceStart, i - pieceStart);
                string normalized;
                try
                {
                    normalized = piece.Normalize(_form);
                }
                catch (ArgumentException)
                {
                    normalized = piece;
                }

                builder.Append(normalized, text.Start[pieceStart], text.End[i - 1]);
                pieceStart = i;
            }

            return builder.Build();
        }

        private static bool StartsComposition(string value, int index)
        {
            char c = value[index];
            if (char.IsLowSurrogate(c))
                return false;
            // Hangul vowel and trailing jamo (and their extended blocks) compose with the preceding syllable part.
            if ((c >= '\u1160' && c <= '\u11FF') || (c >= '\uD7B0' && c <= '\uD7FF'))
                return false;
            var category = CharUnicodeInfo.GetUnicodeCategory(value, index);
            return category != UnicodeCategory.NonSpacingMark
                && category != UnicodeCategory.SpacingCombiningMark
                && category != UnicodeCategory.EnclosingMark;
        }
    }

    /// <summary><c>Strip</c>: removes leading and/or trailing whitespace.</summary>
    internal sealed class StripNormalizer : TextNormalizerStep
    {
        private readonly bool _left;
        private readonly bool _right;

        internal StripNormalizer(bool left, bool right)
        {
            _left = left;
            _right = right;
        }

        internal override AlignedText Apply(AlignedText text, bool isFirstSegment)
        {
            int begin = 0;
            int end = text.Text.Length;
            if (_left)
            {
                while (begin < end && char.IsWhiteSpace(text.Text[begin]))
                    begin++;
            }

            if (_right)
            {
                while (end > begin && char.IsWhiteSpace(text.Text[end - 1]))
                    end--;
            }

            var builder = new AlignedText.Builder();
            for (int i = begin; i < end; i++)
                builder.Append(text.Text[i], text.Start[i], text.End[i]);
            return builder.Build();
        }
    }

    /// <summary>One <c>decoder</c> stage of a tokenizer.json, transforming the list of token strings.</summary>
    internal abstract class TokenDecoderStep
    {
        internal abstract List<string> Apply(List<string> tokens);

        internal static string Decode(List<string> tokens, IReadOnlyList<TokenDecoderStep> stages)
        {
            var decoded = new List<string>(tokens);
            foreach (var step in stages)
                decoded = step.Apply(decoded);
            return string.Concat(decoded);
        }
    }

    /// <summary><c>Replace</c> decoder: replaces a pattern in every token.</summary>
    internal sealed class ReplaceDecoder : TokenDecoderStep
    {
        private readonly Regex _pattern;
        private readonly string _content;

        internal ReplaceDecoder(Regex pattern, string content)
        {
            _pattern = pattern;
            _content = content;
        }

        internal override List<string> Apply(List<string> tokens)
            => tokens.Select(token => _pattern.Replace(token, _content.Replace("$", "$$"))).ToList();
    }

    /// <summary><c>ByteFallback</c> decoder: runs of <c>&lt;0xNN&gt;</c> pieces become the UTF-8 text of their bytes,
    /// or one U+FFFD per byte when the bytes are not valid UTF-8, as the <c>tokenizers</c> decoder does.</summary>
    internal sealed class ByteFallbackDecoder : TokenDecoderStep
    {
        internal override List<string> Apply(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            var pending = new List<byte>();

            void Flush()
            {
                if (pending.Count == 0)
                    return;

                var strict = new UTF8Encoding(false, true);
                try
                {
                    result.Add(strict.GetString(pending.ToArray()));
                }
                catch (DecoderFallbackException)
                {
                    for (int i = 0; i < pending.Count; i++)
                        result.Add("\uFFFD");
                }

                pending.Clear();
            }

            foreach (var token in tokens)
            {
                if (TryParseByteToken(token, out byte value))
                {
                    pending.Add(value);
                    continue;
                }

                Flush();
                result.Add(token);
            }

            Flush();
            return result;
        }

        internal static bool TryParseByteToken(string token, out byte value)
        {
            value = 0;
            return token.Length == 6
                && token.StartsWith("<0x", StringComparison.Ordinal)
                && token[5] == '>'
                && byte.TryParse(token.Substring(3, 2), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out value);
        }
    }

    /// <summary><c>ByteLevel</c> decoder: maps the GPT-2 byte alphabet back to bytes and UTF-8-decodes the joined
    /// tokens (characters outside the alphabet, such as an added token, contribute their own UTF-8 bytes).</summary>
    internal sealed class ByteLevelDecoder : TokenDecoderStep
    {
        private readonly Dictionary<char, byte> _decoder;

        internal ByteLevelDecoder()
        {
            _decoder = new Dictionary<char, byte>(256);
            foreach (var pair in Algorithms.BpeTokenizer.BuildByteToUnicode())
                _decoder[pair.Value] = pair.Key;
        }

        internal override List<string> Apply(List<string> tokens)
        {
            var bytes = new List<byte>();
            foreach (var token in tokens)
            {
                foreach (char c in token)
                {
                    if (_decoder.TryGetValue(c, out byte b))
                        bytes.Add(b);
                    else
                        bytes.AddRange(Encoding.UTF8.GetBytes(c.ToString()));
                }
            }

            return new List<string> { Encoding.UTF8.GetString(bytes.ToArray()) };
        }
    }

    /// <summary><c>WordPiece</c> decoder: a continuation piece loses its prefix, every other piece but the first
    /// gets a leading space; <c>cleanup</c> removes the tokenization spaces before punctuation and contractions.</summary>
    internal sealed class WordPieceDecoder : TokenDecoderStep
    {
        private readonly string _prefix;
        private readonly bool _cleanup;

        internal WordPieceDecoder(string prefix, bool cleanup)
        {
            _prefix = prefix;
            _cleanup = cleanup;
        }

        internal override List<string> Apply(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            for (int i = 0; i < tokens.Count; i++)
            {
                var token = tokens[i];
                if (i != 0)
                {
                    token = _prefix.Length > 0 && token.StartsWith(_prefix, StringComparison.Ordinal)
                        ? token.Substring(_prefix.Length)
                        : " " + token;
                }

                if (_cleanup)
                {
                    token = token.Replace(" .", ".").Replace(" ?", "?").Replace(" !", "!").Replace(" ,", ",")
                        .Replace(" ' ", "'").Replace(" n't", "n't").Replace(" 'm", "'m").Replace(" do not", " don't")
                        .Replace(" 's", "'s").Replace(" 've", "'ve").Replace(" 're", "'re");
                }

                result.Add(token);
            }

            return result;
        }
    }

    /// <summary><c>BPEDecoder</c>: the end-of-word suffix becomes a space, and the last token's is dropped.</summary>
    internal sealed class BpeSuffixDecoder : TokenDecoderStep
    {
        private readonly string _suffix;

        internal BpeSuffixDecoder(string suffix)
        {
            _suffix = suffix;
        }

        internal override List<string> Apply(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            for (int i = 0; i < tokens.Count; i++)
                result.Add(_suffix.Length == 0 ? tokens[i] : tokens[i].Replace(_suffix, i == tokens.Count - 1 ? string.Empty : " "));
            return result;
        }
    }

    /// <summary><c>Fuse</c> decoder: joins all tokens into one.</summary>
    internal sealed class FuseDecoder : TokenDecoderStep
    {
        internal override List<string> Apply(List<string> tokens) => new List<string> { string.Concat(tokens) };
    }

    /// <summary><c>Strip</c> decoder: removes up to <c>start</c> leading and <c>stop</c> trailing occurrences of a
    /// character from every token.</summary>
    internal sealed class StripDecoder : TokenDecoderStep
    {
        private readonly char _content;
        private readonly int _start;
        private readonly int _stop;

        internal StripDecoder(char content, int start, int stop)
        {
            _content = content;
            _start = start;
            _stop = stop;
        }

        internal override List<string> Apply(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            foreach (var token in tokens)
            {
                int begin = 0;
                while (begin < _start && begin < token.Length && token[begin] == _content)
                    begin++;

                int end = token.Length;
                int removed = 0;
                while (removed < _stop && end > begin && token[end - 1] == _content)
                {
                    end--;
                    removed++;
                }

                result.Add(token.Substring(begin, end - begin));
            }

            return result;
        }
    }

    /// <summary><c>Metaspace</c> decoder: the replacement character becomes a space, and the space it stands for at
    /// the start of the first token is dropped unless <c>prepend_scheme</c> is <c>never</c>.</summary>
    internal sealed class MetaspaceDecoder : TokenDecoderStep
    {
        private readonly string _replacement;
        private readonly bool _stripLeadingSpace;

        internal MetaspaceDecoder(string replacement, bool stripLeadingSpace)
        {
            _replacement = replacement;
            _stripLeadingSpace = stripLeadingSpace;
        }

        internal override List<string> Apply(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            for (int i = 0; i < tokens.Count; i++)
            {
                var token = tokens[i].Replace(_replacement, " ");
                if (i == 0 && _stripLeadingSpace && token.StartsWith(" ", StringComparison.Ordinal))
                    token = token.Substring(1);
                result.Add(token);
            }

            return result;
        }
    }

    /// <summary>How a BPE tokenizer.json splits normalized text into words before BPE.</summary>
    internal enum BpePreTokenization
    {
        /// <summary>The pre-tokenizer regex (GPT-2's by default).</summary>
        Regex,

        /// <summary>No pre-tokenizer: BPE runs over the whole normalized segment (Llama / Mistral).</summary>
        WholeText,

        /// <summary>Metaspace with <c>split: true</c>: a word starts at every replacement character.</summary>
        MetaspaceSplit
    }

    /// <summary>A Split stage partitions each span left by the preceding stage, keeping normalized-text coordinates.</summary>
    internal sealed class BpeSplitStage
    {
        private readonly Regex _pattern;
        private readonly string _behavior;
        private readonly bool _invert;

        internal BpeSplitStage(Regex pattern, string behavior, bool invert)
        {
            if (behavior is not ("Removed" or "Isolated" or "MergedWithPrevious" or "MergedWithNext" or "Contiguous"))
                throw new NotSupportedException($"The tokenizer.json Split behavior '{behavior}' is not supported.");
            _pattern = pattern;
            _behavior = behavior;
            _invert = invert;
        }

        internal void Apply(string text, int index, int length, List<(int Index, int Length)> output)
        {
            int first = output.Count;
            bool previousDelimiter = false;
            void Emit(int start, int count, bool matched)
            {
                if (count == 0) return;
                bool delimiter = matched != _invert;
                if (delimiter && _behavior == "Removed") return;
                bool merge = _behavior switch
                {
                    "MergedWithPrevious" => delimiter && !previousDelimiter,
                    "MergedWithNext" => !delimiter && previousDelimiter,
                    "Contiguous" => delimiter == previousDelimiter,
                    _ => false,
                };
                // Never rejoin a boundary introduced by an earlier stage.
                if (merge && output.Count > first)
                {
                    var prior = output[output.Count - 1];
                    output[output.Count - 1] = (prior.Index, prior.Length + count);
                }
                else
                    output.Add((start, count));
                previousDelimiter = delimiter;
            }

            int cursor = index;
            for (var match = _pattern.Match(text, index, length); match.Success; match = match.NextMatch())
            {
                Emit(cursor, match.Index - cursor, matched: false);
                Emit(match.Index, match.Length, matched: true);
                cursor = match.Index + match.Length;
            }
            Emit(cursor, index + length - cursor, matched: false);
        }
    }

    /// <summary>
    /// The tokenizer.json stages a <see cref="Algorithms.BpeTokenizer"/> applies around BPE, as the Hugging Face
    /// <c>tokenizers</c> pipeline does: normalizer, pre-tokenization, the model's <c>byte_fallback</c> and
    /// <c>fuse_unk</c>, post-processor specials and offset trimming, and decoders.
    /// </summary>
    internal sealed class BpePipelineOptions
    {
        internal IReadOnlyList<TextNormalizerStep> Normalizers { get; set; } = Array.Empty<TextNormalizerStep>();

        internal BpePreTokenization PreTokenization { get; set; } = BpePreTokenization.Regex;

        internal IReadOnlyList<BpeSplitStage> SplitStages { get; set; } = Array.Empty<BpeSplitStage>();

        internal string? EndOfWordSuffix { get; set; }

        /// <summary>Whether Hugging Face reads the files as a <c>CLIPTokenizer</c>, which replaces the end-of-word marker with a
        /// space after the decoders.</summary>
        internal bool DecodesAsClip { get; set; }

        internal string MetaspaceReplacement { get; set; } = "▁";

        internal bool ByteFallback { get; set; }

        internal bool FuseUnknown { get; set; }

        /// <summary>The decoders; null keeps the tokenizer's built-in decoding.</summary>
        internal IReadOnlyList<TokenDecoderStep>? Decoders { get; set; }

        /// <summary>Specials before a single sequence; null keeps the BOS / Cls-Sep policy.</summary>
        internal IReadOnlyList<string>? PostProcessorPrefix { get; set; }

        /// <summary>Specials after a single sequence; null keeps the BOS / Cls-Sep policy.</summary>
        internal IReadOnlyList<string>? PostProcessorSuffix { get; set; }

        /// <summary>Whether offsets exclude the whitespace a token carries (<c>trim_offsets</c>).</summary>
        internal bool TrimOffsets { get; set; }
    }
}
