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
                if (match.Length == 0)
                    continue;

                for (int i = last; i < match.Index; i++)
                    builder.Append(text.Text[i], text.Start[i], text.End[i]);

                builder.Append(_content, text.Start[match.Index], text.End[match.Index + match.Length - 1]);
                last = match.Index + match.Length;
            }

            for (int i = last; i < text.Text.Length; i++)
                builder.Append(text.Text[i], text.Start[i], text.End[i]);

            return builder.Build();
        }
    }

    /// <summary><c>Lowercase</c>.</summary>
    internal sealed class LowercaseNormalizer : TextNormalizerStep
    {
        internal override AlignedText Apply(AlignedText text, bool isFirstSegment)
        {
            var chars = text.Text.ToCharArray();
            for (int i = 0; i < chars.Length; i++)
                chars[i] = char.ToLowerInvariant(chars[i]);
            return new AlignedText(new string(chars), text.Start, text.End);
        }
    }

    /// <summary><c>NFC</c> / <c>NFD</c> / <c>NFKC</c> / <c>NFKD</c>, applied per text element so each output
    /// character keeps the alignment of the grapheme it came from.</summary>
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
                // An unpaired surrogate: fall through to the per-element pass, which keeps it as it is.
            }

            var builder = new AlignedText.Builder();
            var enumerator = StringInfo.GetTextElementEnumerator(text.Text);
            while (enumerator.MoveNext())
            {
                int index = enumerator.ElementIndex;
                string element = enumerator.GetTextElement();
                string normalized;
                try
                {
                    normalized = element.Normalize(_form);
                }
                catch (ArgumentException)
                {
                    // An unpaired surrogate cannot be normalized; it is kept as it is.
                    normalized = element;
                }

                builder.Append(normalized, text.Start[index], text.End[index + element.Length - 1]);
            }

            return builder.Build();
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
                        result.Add("�");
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

    /// <summary>
    /// The tokenizer.json stages a <see cref="Algorithms.BpeTokenizer"/> applies around BPE, as the Hugging Face
    /// <c>tokenizers</c> pipeline does: normalizer, pre-tokenization, the model's <c>byte_fallback</c> and
    /// <c>fuse_unk</c>, post-processor specials and offset trimming, and decoders.
    /// </summary>
    internal sealed class BpePipelineOptions
    {
        internal IReadOnlyList<TextNormalizerStep> Normalizers { get; set; } = Array.Empty<TextNormalizerStep>();

        internal BpePreTokenization PreTokenization { get; set; } = BpePreTokenization.Regex;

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
